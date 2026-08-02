// test_qec — off-board proof of the TX QEC null-solver math (daemon/qecmath.h) under qemu.
//
// Synthesizes the MONITOR's view of an impaired CW session exactly as the contract states it:
// TX baseband tone at +off with an IQ-imbalance matrix (the same K-R9 math pb_derive builds)
// and a DC (LO-leak) term, then the whole spectrum shifted by +fs/MON_LO_DIV because the
// monitor RX LO is declared that far below the TX carrier. Asserts:
//   1. qec_flip_detect finds the tone and calls the orientation right (both polarities).
//   2. Measured image dBc matches the analytic IRR of the planted imbalance within 2 dB.
//   3. qec_descend, fed by re-synthesis with the candidate knobs (plant ∘ correction),
//      drives LO and image down >= 25 dB and recovers the plant within tight tolerance.
// Runs on x86-hosted qemu-aarch64 like the rest of the suite: the math is proven before it
// ever judges hardware.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "../daemon/qecmath.h"

#define FS 61440000.0
#define OFF 6000000.0
#define NSAMP 262144

// impairment model = the daemon's pb_derive matrix + DC, applied to a clean −6 dBFS tone,
// then rotated by +fs/MON_LO_DIV (the monitor LO shift); conj mirrors the final stream.
static void synth(std::vector<int16_t> &out, double g_db, double p_deg, int dci, int dcq, int conj) {
	out.resize(2 * NSAMP);
	double gi = pow(10.0, g_db / 40.0);
	double gq = pow(10.0, -g_db / 40.0);
	double th = p_deg * M_PI / 180.0 / 2.0;
	double m00 = gi * cos(th), m01 = gi * sin(th), m10 = gq * sin(th), m11 = gq * cos(th);
	double amp = 32767.0 * pow(10.0, -6.0 / 20.0);
	double wt = 2.0 * M_PI * OFF / FS;
	double ws = 2.0 * M_PI * (FS / MON_LO_DIV) / FS;
	for(uint32_t n = 0; n < NSAMP; n++) {
		double i0 = amp * cos(wt * n);
		double q0 = amp * sin(wt * n);
		double i1 = m00 * i0 + m01 * q0 + dci;
		double q1 = m10 * i0 + m11 * q0 + dcq;
		double cs = cos(ws * n), sn = sin(ws * n);
		double i2 = i1 * cs - q1 * sn;
		double q2 = i1 * sn + q1 * cs;
		if(conj) {
			q2 = -q2;
		}
		out[2 * n] = (int16_t)lrint(i2 > 32767 ? 32767 : (i2 < -32768 ? -32768 : i2));
		out[2 * n + 1] = (int16_t)lrint(q2 > 32767 ? 32767 : (q2 < -32768 ? -32768 : q2));
	}
}

static double analytic_irr_db(double g_db, double p_deg) {
	double g = pow(10.0, g_db / 20.0);
	double p = p_deg * M_PI / 180.0;
	double num = g * g - 2.0 * g * cos(p) + 1.0;
	double den = g * g + 2.0 * g * cos(p) + 1.0;
	return 10.0 * log10(num / den + 1e-30);
}

static int fails = 0;
#define CHECK(cond, ...) do { if(!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } } while(0)

int main(void) {
	vsg_init();
	std::vector<int16_t> s;
	std::vector<double> acc(QEC_NFFT);
	double shift = FS / MON_LO_DIV;

	// --- 1. orientation detection, both polarities ---
	synth(s, 0.5, 2.0, 300, -200, 0);
	CHECK(qec_spectrum(s.data(), NSAMP, 24, acc.data()) == 0, "spectrum");
	double tone_db = 0;
	int flip = qec_flip_detect(acc.data(), OFF, FS, 2, 12.0, &tone_db);
	CHECK(flip == 0, "flip detect natural: got %d", flip);
	synth(s, 0.5, 2.0, 300, -200, 1);
	qec_spectrum(s.data(), NSAMP, 24, acc.data());
	flip = qec_flip_detect(acc.data(), OFF, FS, 2, 12.0, &tone_db);
	CHECK(flip == 1, "flip detect conj: got %d", flip);

	// --- 2. measured image dBc vs the analytic IRR ---
	struct { double g, p; } cases[] = { { 0.5, 2.0 }, { 0.2, 0.8 }, { 1.0, 0.0 }, { 0.0, 3.0 } };
	for(auto &cs : cases) {
		synth(s, cs.g, cs.p, 0, 0, 0);
		qec_spectrum(s.data(), NSAMP, 24, acc.data());
		int b_tone = qec_bin_of(OFF + shift, FS);
		int b_img = qec_bin_of(-OFF + shift, FS);
		double meas = qec_win_db(acc.data(), b_img, 2) - qec_win_db(acc.data(), b_tone, 2);
		double want = analytic_irr_db(cs.g, cs.p);
		CHECK(fabs(meas - want) < 2.0, "IRR g=%.1f p=%.1f: meas %.1f vs analytic %.1f dBc", cs.g, cs.p, meas, want);
	}

	// --- 3. full descent: correction knobs compose with the plant; nulls must land ---
	const double PG = 0.6, PP = 1.5;
	const int PDI = 420, PDQ = -310;
	double k_g = 0, k_p = 0;
	int k_di = 0, k_dq = 0;
	auto meas_at = [&](int bin) -> double {
		synth(s, PG + k_g, PP + k_p, PDI + k_di, PDQ + k_dq, 0);
		qec_spectrum(s.data(), NSAMP, 8, acc.data());
		return qec_win_db(acc.data(), bin, 2);
	};
	int b_tone = qec_bin_of(OFF + shift, FS);
	int b_lo = qec_bin_of(shift, FS);
	int b_img = qec_bin_of(-OFF + shift, FS);
	double tone_ref = 0;
	{
		synth(s, PG, PP, PDI, PDQ, 0);
		qec_spectrum(s.data(), NSAMP, 24, acc.data());
		tone_ref = qec_win_db(acc.data(), b_tone, 2);
	}
	double lo0 = meas_at(b_lo), img0 = meas_at(b_img);

	struct qec_axis axdc[2] = { { 0, 400.0, 8.0, -4000.0, 4000.0 }, { 0, 400.0, 8.0, -4000.0, 4000.0 } };
	double lo1 = qec_descend([&]() { return meas_at(b_lo); },
		[&](int a, double v) { if(a == 0) { k_di = (int)lrint(v); } else { k_dq = (int)lrint(v); } },
		axdc, 2, 4);
	struct qec_axis aximg[2] = { { 0, 0.4, 0.01, -3.0, 3.0 }, { 0, 1.0, 0.03, -6.0, 6.0 } };
	double img1 = qec_descend([&]() { return meas_at(b_img); },
		[&](int a, double v) { if(a == 0) { k_g = v; } else { k_p = v; } },
		aximg, 2, 5);

	printf("descent: LO %.1f -> %.1f dBc, image %.1f -> %.1f dBc\n", lo0 - tone_ref, lo1 - tone_ref, img0 - tone_ref, img1 - tone_ref);
	printf("plant dc(%d,%d) iq(%.2f,%.2f) | knobs dc(%d,%d) iq(%.2f,%.2f)\n", PDI, PDQ, PG, PP, k_di, k_dq, k_g, k_p);
	CHECK(lo0 - lo1 >= 25.0, "LO null depth: %.1f dB improvement", lo0 - lo1);
	CHECK(img0 - img1 >= 25.0, "image null depth: %.1f dB improvement", img0 - img1);
	CHECK(abs(k_di + PDI) <= 12 && abs(k_dq + PDQ) <= 12, "dc recovery: knobs (%d,%d) vs plant (%d,%d)", k_di, k_dq, PDI, PDQ);
	CHECK(fabs(k_g + PG) <= 0.06 && fabs(k_p + PP) <= 0.15, "iq recovery: knobs (%.2f,%.2f) vs plant (%.2f,%.2f)", k_g, k_p, PG, PP);

	// --- 4. qec_null2d far-null recovery: the 2026-07-22 field stall class. Plant a DC null
	// far outside a step schedule's total reach (~1k counts); the paraboloid jump must land
	// it from zero AND from a stale wrong start (the exact bench failure: trims converged at
	// a previous operating point, descent stalled at -19.5 dBc).
	{
		const double PG4 = 1.2, PP4 = -3.5;
		const int PDI4 = 2600, PDQ4 = -2900;
		double j_g = 0, j_p = 0;
		int j_di = 0, j_dq = 0;
		auto meas4 = [&](int bin) -> double {
			synth(s, PG4 + j_g, PP4 + j_p, PDI4 + j_di, PDQ4 + j_dq, 0);
			qec_spectrum(s.data(), NSAMP, 8, acc.data());
			return qec_win_db(acc.data(), bin, 2);
		};
		auto setdc = [&](int a, double v) { if(a == 0) { j_di = (int)lrint(v); } else { j_dq = (int)lrint(v); } };
		double lo40 = meas4(b_lo);
		struct qec_axis ax4[2] = { { 0, 200.0, 8.0, -4000.0, 4000.0 }, { 0, 200.0, 8.0, -4000.0, 4000.0 } };
		double d4[2] = { 800.0, 800.0 };
		double lo41 = qec_null2d([&]() { return meas4(b_lo); }, setdc, ax4, d4, 2);
		printf("null2d from zero: LO %.1f -> %.1f | knobs (%d,%d) vs plant (%d,%d)\n", lo40, lo41, j_di, j_dq, PDI4, PDQ4);
		CHECK(lo40 - lo41 >= 30.0, "far-null from zero: %.1f dB improvement", lo40 - lo41);
		CHECK(abs(j_di + PDI4) <= 12 && abs(j_dq + PDQ4) <= 12, "far-null dc recovery: knobs (%d,%d) vs plant (%d,%d)", j_di, j_dq, PDI4, PDQ4);

		// stale-start replay: begin at the 07-22 field trims (-924,+954); start-independence
		// is the whole point of the jump
		j_di = -924;
		j_dq = 954;
		struct qec_axis ax4b[2] = { { -924.0, 200.0, 8.0, -4000.0, 4000.0 }, { 954.0, 200.0, 8.0, -4000.0, 4000.0 } };
		double lo42 = qec_null2d([&]() { return meas4(b_lo); }, setdc, ax4b, d4, 2);
		CHECK(lo40 - lo42 >= 30.0, "far-null stale start: %.1f dB improvement", lo40 - lo42);
		CHECK(abs(j_di + PDI4) <= 12 && abs(j_dq + PDQ4) <= 12, "stale-start dc recovery: knobs (%d,%d)", j_di, j_dq);

		// image leg through the same solver
		auto setiq = [&](int a, double v) { if(a == 0) { j_g = v; } else { j_p = v; } };
		double img40 = meas4(b_img);
		struct qec_axis ax4i[2] = { { 0, 0.15, 0.01, -3.0, 3.0 }, { 0, 0.4, 0.03, -6.0, 6.0 } };
		double d4i[2] = { 0.5, 1.2 };
		double img41 = qec_null2d([&]() { return meas4(b_img); }, setiq, ax4i, d4i, 2);
		CHECK(img40 - img41 >= 25.0, "null2d image: %.1f dB improvement", img40 - img41);
		CHECK(fabs(j_g + PG4) <= 0.06 && fabs(j_p + PP4) <= 0.15, "null2d iq recovery: (%.2f,%.2f) vs plant (%.2f,%.2f)", j_g, j_p, PG4, PP4);
	}

	if(fails) {
		printf("test_qec: %d FAILURES\n", fails);
		return 1;
	}
	printf("test_qec: all checks pass\n");
	return 0;
}
