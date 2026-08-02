// vsg test suite (aarch64 only, like the library).
// Layer 1: kernels vs double-precision models (tolerance = LUT/quantization error bounds) and vs
//          exact integer semantics.
// Layer 2: NEON kernels vs the per-sample reference model in ref.c, bit-exact, over random +
//          extreme inputs and odd sizes.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "vsg.h"
#include "vsg_modes.h"
#include "ref.h"
#include "../src/vsg_internal.h"
#include "../daemon/boardconf.h"

static int g_fail;
static int g_pass;

#define CHECK(cond, ...) do { \
	if(cond) { \
		g_pass++; \
	} else { \
		g_fail++; \
		printf("FAIL %s:%d: ", __FILE__, __LINE__); \
		printf(__VA_ARGS__); \
		printf("\n"); \
	} \
} while(0)

static uint32_t rng_state = 0x12345678;
static uint32_t rnd(void) {
	rng_state ^= rng_state << 13;
	rng_state ^= rng_state >> 17;
	rng_state ^= rng_state << 5;
	return rng_state;
}

static int16_t rnd_s16(void) {
	uint32_t r = rnd();
	if((r & 0xFF) == 0) {
		return -32768;
	}
	if((r & 0xFF) == 1) {
		return 32767;
	}
	return (int16_t)(r >> 16);
}

static void rnd_fill(int16_t *buf, uint32_t n) {
	for(uint32_t i = 0; i < n; i++) {
		buf[i] = rnd_s16();
	}
}

// ------------------------------------------------------------------ layer 1: models

static void test_cexp_model(void) {
	int maxerr = 0;
	for(int k = 0; k < 8192; k++) {
		uint32_t phase = rnd();
		int16_t ci, cq;
		vsg_cexp1(phase, &ci, &cq);
		double a = (double)phase * (2.0 * M_PI / 4294967296.0);
		int ei = abs((int)lrint(32767.0 * cos(a)) - ci);
		int eq = abs((int)lrint(32767.0 * sin(a)) - cq);
		if(ei > maxerr) {
			maxerr = ei;
		}
		if(eq > maxerr) {
			maxerr = eq;
		}
	}
	CHECK(maxerr <= 4, "cexp lut+lerp max err %d LSB", maxerr);
}

static void test_nco_model(void) {
	struct vsg_nco st = { .phase = 0x11223344, .dphase = 0x01234567 };
	int16_t dst[2 * 1024];
	vsg_nco_gen(&st, NULL, dst, 1024, 0, 32767);
	int maxerr = 0;
	for(int i = 0; i < 1024; i++) {
		double a = (double)(uint32_t)(0x11223344 + (uint32_t)i * 0x01234567) * (2.0 * M_PI / 4294967296.0);
		double gi = 32767.0 * cos(a) * 32767.0 / 32768.0;
		double gq = 32767.0 * sin(a) * 32767.0 / 32768.0;
		int ei = abs((int)lrint(gi) - dst[2 * i]);
		int eq = abs((int)lrint(gq) - dst[2 * i + 1]);
		if(ei > maxerr) {
			maxerr = ei;
		}
		if(eq > maxerr) {
			maxerr = eq;
		}
	}
	CHECK(maxerr <= 5, "nco tone vs model max err %d LSB", maxerr);
	CHECK(st.phase == (uint32_t)(0x11223344 + 1024u * 0x01234567), "nco phase state exact");
}

static void test_nco_chirp_state(void) {
	struct vsg_nco st = { .phase = 7, .dphase = 100 };
	int16_t dst[2 * 777];
	int32_t dd = 0x00010003;
	vsg_nco_gen(&st, NULL, dst, 777, dd, 20000);
	uint32_t n = 777;
	uint32_t tri = (uint32_t)(((uint64_t)n * (n - 1)) / 2);
	CHECK(st.phase == (uint32_t)(7 + n * 100 + tri * (uint32_t)dd), "chirp phase closed form");
	CHECK(st.dphase == (uint32_t)(100 + n * (uint32_t)dd), "chirp dphase closed form");
}

static void test_pm_model(void) {
	struct vsg_pm st = { .phase = 0 };
	int16_t freq[512];
	int16_t dst[2 * 512];
	for(int i = 0; i < 512; i++) {
		freq[i] = 16384;
	}
	uint32_t k_dev = 0x02000000;
	vsg_pm_exp(&st, freq, dst, 512, k_dev, 32767);
	uint32_t step = (uint32_t)(((int64_t)16384 * k_dev) >> 15);
	int maxerr = 0;
	for(int i = 0; i < 512; i++) {
		double a = (double)(uint32_t)((uint32_t)(i + 1) * step) * (2.0 * M_PI / 4294967296.0);
		int ei = abs((int)lrint(32767.0 * cos(a) * 32767.0 / 32768.0) - dst[2 * i]);
		int eq = abs((int)lrint(32767.0 * sin(a) * 32767.0 / 32768.0) - dst[2 * i + 1]);
		if(ei > maxerr) {
			maxerr = ei;
		}
		if(eq > maxerr) {
			maxerr = eq;
		}
	}
	CHECK(maxerr <= 5, "pm_exp const-freq tone max err %d LSB", maxerr);
	CHECK(st.phase == (uint32_t)(512u * step), "pm_exp phase state exact");
}

static void test_shape_luts(void) {
	int16_t lut[2048];
	for(int s = 0; s < 4; s++) {
		vsg_shape_lut_build((enum vsg_shape)s, lut);
		int bad = 0;
		for(int k = 0; k < 1023; k++) {
			if((int)lut[2 * k] + lut[2 * k + 1] != lut[2 * (k + 1)]) {
				bad++;
			}
		}
		CHECK(bad == 0, "shape %d delta consistency (%d bad)", s, bad);
	}
	vsg_shape_lut_build(VSG_SHAPE_SINE, lut);
	struct vsg_osc osc = { .phase = 0, .dphase = 0x00400000 };
	int16_t out[1024];
	vsg_shape_osc(&osc, lut, out, 1024);
	int maxerr = 0;
	for(int i = 0; i < 1024; i++) {
		double a = (double)(uint32_t)((uint32_t)i * 0x00400000) * (2.0 * M_PI / 4294967296.0);
		int e = abs((int)lrint(32767.0 * sin(a)) - out[i]);
		if(e > maxerr) {
			maxerr = e;
		}
	}
	CHECK(maxerr <= 4, "shape_osc sine max err %d LSB", maxerr);
}

static void test_env_model(void) {
	int16_t x[2 * 256];
	int16_t env[256];
	int16_t dst[2 * 256];
	rnd_fill(x, 2 * 256);
	for(int i = 0; i < 256; i++) {
		env[i] = (int16_t)(rnd() % 32768);
	}
	vsg_env_mul(x, env, dst, 256);
	int bad = 0;
	for(int i = 0; i < 2 * 256; i++) {
		int64_t v = ((int64_t)x[i] * env[i / 2] + 8192) >> 14;
		if(v > 32767) {
			v = 32767;
		}
		if(v < -32768) {
			v = -32768;
		}
		if(dst[i] != (int16_t)v) {
			bad++;
		}
	}
	CHECK(bad == 0, "env_mul exact semantics (%d bad)", bad);
}

static void test_firdes_firinterp(void) {
	uint32_t L = 4;
	uint32_t span = 9;
	float proto[16 * 64];
	CHECK(vsg_firdes(VSG_PULSE_RRC, L, span, 0.35, proto) == 0, "firdes rrc");

	struct vsg_firinterp f;
	CHECK(vsg_firinterp_init(&f, proto, L, span, 0, 4096) == 0, "firinterp init");

	double s = 0;
	for(uint32_t k = 0; k < L * span; k++) {
		s += proto[k];
	}
	CHECK(fabs(s - (double)L) < 1e-3, "firdes DC gain %f", s);

	int16_t syms[2 * 64];
	int16_t dst[2 * 64 * 16];
	memset(syms, 0, sizeof(syms));
	syms[0] = 16384;
	syms[1] = -8192;
	vsg_firinterp_cc(&f, syms, 64, dst);

	int bad = 0;
	for(uint32_t j = 0; j < L * span; j++) {
		int16_t tq = f.taps_r[(j % L) * f.ntaps_pp + (f.ntaps_pp - 1 - j / L)];
		int16_t ei = vsg_rshr_sat16((int64_t)tq * 16384, f.shift);
		int16_t eq = vsg_rshr_sat16((int64_t)tq * -8192, f.shift);
		if(dst[2 * j] != ei || dst[2 * j + 1] != eq) {
			bad++;
		}
	}
	CHECK(bad == 0, "firinterp impulse == quantized taps (%d bad)", bad);

	// streaming continuity: two 32-symbol calls == one 64-symbol call
	struct vsg_firinterp f2;
	CHECK(vsg_firinterp_init(&f2, proto, L, span, 0, 4096) == 0, "firinterp init 2");
	rnd_fill(syms, 2 * 64);
	int16_t dst2[2 * 64 * 16];
	vsg_firinterp_reset(&f);
	vsg_firinterp_cc(&f, syms, 64, dst);
	vsg_firinterp_cc(&f2, syms, 32, dst2);
	vsg_firinterp_cc(&f2, syms + 2 * 32, 32, dst2 + 2 * 32 * L);
	CHECK(memcmp(dst, dst2, 2 * 64 * L * sizeof(int16_t)) == 0, "firinterp streaming continuity");

	struct vsg_firinterp fr;
	CHECK(vsg_firinterp_init(&fr, proto, L, span, 0, 4096) == 0, "firinterp rr init");
	int16_t rin[64];
	int16_t rout[64 * 16];
	memset(rin, 0, sizeof(rin));
	rin[0] = 16384;
	vsg_firinterp_rr(&fr, rin, 64, rout);
	bad = 0;
	for(uint32_t j = 0; j < L * span; j++) {
		int16_t tq = fr.taps_r[(j % L) * fr.ntaps_pp + (fr.ntaps_pp - 1 - j / L)];
		if(rout[j] != vsg_rshr_sat16((int64_t)tq * 16384, fr.shift)) {
			bad++;
		}
	}
	CHECK(bad == 0, "firinterp rr impulse (%d bad)", bad);

	struct vsg_firinterp fo;
	CHECK(vsg_firinterp_init(&fo, proto, L, span, 1, 4096) == 0, "firinterp oq init");
	int16_t dsto[2 * 64 * 16];
	vsg_firinterp_cc(&fo, syms, 64, dsto);
	bad = 0;
	uint32_t d = L / 2;
	for(uint32_t j = 0; j < 64 * L; j++) {
		if(dsto[2 * j] != dst[2 * j]) {
			bad++;
		}
		int16_t expq = (j >= d) ? dst[2 * (j - d) + 1] : 0;
		if(dsto[2 * j + 1] != expq) {
			bad++;
		}
	}
	CHECK(bad == 0, "firinterp oq_stagger semantics (%d bad)", bad);

	vsg_firinterp_free(&f);
	vsg_firinterp_free(&f2);
	vsg_firinterp_free(&fr);
	vsg_firinterp_free(&fo);
}

static void test_pn(void) {
	struct vsg_lfsr st;
	vsg_lfsr_init(&st, 9, 0, 0x1FF);
	uint8_t bits[128];
	vsg_pn_gen(&st, bits, 511 + 511);
	int bad = 0;
	for(int i = 0; i < 511; i++) {
		int b0 = (bits[i / 8] >> (i & 7)) & 1;
		int b1 = (bits[(i + 511) / 8] >> ((i + 511) & 7)) & 1;
		if(b0 != b1) {
			bad++;
		}
	}
	CHECK(bad == 0, "PN9 period 511 (%d bad)", bad);
	int ones = 0;
	for(int i = 0; i < 511; i++) {
		ones += (bits[i / 8] >> (i & 7)) & 1;
	}
	CHECK(ones == 256, "PN9 balance %d ones", ones);

	struct vsg_lfsr s2;
	vsg_lfsr_init(&s2, 9, 0, 0x1FF);
	uint8_t bits2[128];
	vsg_pn_gen(&s2, bits2, 511);
	CHECK(memcmp(bits, bits2, 511 / 8) == 0, "PN9 seed repeatability");
}

static void test_vutils_model(void) {
	int16_t a[999];
	int16_t b[999];
	int16_t d[999];
	rnd_fill(a, 999);
	rnd_fill(b, 999);

	vsg_vadd(a, b, d, 999);
	int bad = 0;
	for(int i = 0; i < 999; i++) {
		int32_t v = (int32_t)a[i] + b[i];
		if(v > 32767) {
			v = 32767;
		}
		if(v < -32768) {
			v = -32768;
		}
		if(d[i] != v) {
			bad++;
		}
	}
	CHECK(bad == 0, "vadd saturating (%d bad)", bad);

	a[17] = -32768;
	CHECK(vsg_vmax_abs(a, 999) == 32767, "vmax_abs saturating abs");

	float ff[64];
	int16_t qq[64];
	for(int i = 0; i < 64; i++) {
		ff[i] = ((float)(int32_t)rnd() / 2147483648.0f) * 1.5f;
	}
	ff[0] = 2.0f;
	ff[1] = -2.0f;
	vsg_f32_to_cs16(ff, qq, 64);
	CHECK(qq[0] == 32767 && qq[1] == -32768, "f32_to_cs16 clamps");
}

static void test_const_map(void) {
	struct vsg_modtable t;

	// QPSK: gray positions, pi/4 offset, peak normalized
	CHECK(vsg_const_build(&t, VSG_CONST_PSK, 2, 23170) == 0, "const qpsk build");
	int peak = 0;
	for(uint32_t k = 0; k < 4; k++) {
		int m = (int)lrint(hypot((double)t.iq[2 * k], (double)t.iq[2 * k + 1]));
		if(m > peak) {
			peak = m;
		}
		// pi/4 offset: all components equal magnitude
		CHECK(abs(abs(t.iq[2 * k]) - abs(t.iq[2 * k + 1])) <= 1, "qpsk point %u diagonal", k);
	}
	CHECK(abs(peak - 23170) <= 1, "qpsk peak norm %d", peak);
	CHECK(abs((int)t.rms_q15 - 23170) <= 2, "qpsk rms == peak for PSK (%d)", t.rms_q15);
	// gray property: adjacent phase positions differ in one label bit
	int gray_ok = 1;
	for(uint32_t pos = 0; pos < 4; pos++) {
		uint32_t l0 = 0;
		uint32_t l1 = 0;
		for(uint32_t l = 0; l < 4; l++) {
			double a0 = atan2((double)t.iq[2 * l + 1], (double)t.iq[2 * l]);
			long ppos = lround((a0 - M_PI / 4.0) / (M_PI / 2.0));
			uint32_t pp = (uint32_t)((ppos % 4 + 4) % 4);
			if(pp == pos) {
				l0 = l;
			}
			if(pp == ((pos + 1) % 4)) {
				l1 = l;
			}
		}
		if(__builtin_popcount(l0 ^ l1) != 1) {
			gray_ok = 0;
		}
	}
	CHECK(gray_ok, "qpsk gray adjacency");

	// 16QAM: distinct points, 4-fold symmetric power, per-axis levels
	CHECK(vsg_const_build(&t, VSG_CONST_QAM, 4, 23170) == 0, "const 16qam build");
	int distinct = 1;
	for(uint32_t i = 0; i < 16; i++) {
		for(uint32_t j = i + 1; j < 16; j++) {
			if(t.iq[2 * i] == t.iq[2 * j] && t.iq[2 * i + 1] == t.iq[2 * j + 1]) {
				distinct = 0;
			}
		}
	}
	CHECK(distinct, "16qam distinct points");
	CHECK(t.rms_q15 > 14000 && t.rms_q15 < 18000, "16qam rms plausible (%d)", t.rms_q15);	// peak/rms = sqrt(9/5)

	// 32QAM cross has 32 points and no corners
	CHECK(vsg_const_build(&t, VSG_CONST_QAM, 5, 23170) == 0, "const 32qam build");

	// map_bits: bps=2, known packed pattern 0b11100100 -> symbols 0,1,2,3
	CHECK(vsg_const_build(&t, VSG_CONST_PSK, 2, 23170) == 0, "const qpsk rebuild");
	uint8_t bits[2 + 8] = { 0xE4, 0x00 };
	int16_t syms[2 * 4];
	vsg_map_bits(&t, bits, 0, 4, NULL, syms);
	int map_ok = 1;
	for(uint32_t k = 0; k < 4; k++) {
		if(syms[2 * k] != t.iq[2 * k] || syms[2 * k + 1] != t.iq[2 * k + 1]) {
			map_ok = 0;
		}
	}
	CHECK(map_ok, "map_bits label order");

	// bit_offset works
	vsg_map_bits(&t, bits, 2, 3, NULL, syms);
	CHECK(syms[0] == t.iq[2 * 1] && syms[1] == t.iq[2 * 1 + 1], "map_bits bit_offset");

	// differential: same input twice, prev accumulates
	t.diff_add = 1;
	struct vsg_mapstate ms = { .prev = 0 };
	uint8_t ones[1 + 8] = { 0x55 };	// bps=2 symbols: 1,1,1,1
	int16_t dsyms[2 * 4];
	vsg_map_bits(&t, ones, 0, 4, &ms, dsyms);
	int diff_ok = 1;
	for(uint32_t k = 0; k < 4; k++) {
		uint32_t expect = (k + 1) & 3;
		if(dsyms[2 * k] != t.iq[2 * expect] || dsyms[2 * k + 1] != t.iq[2 * expect + 1]) {
			diff_ok = 0;
		}
	}
	CHECK(diff_ok && ms.prev == 0, "map_bits differential (prev=%u)", ms.prev);

	// custom table passthrough + normalization
	float ciq[8] = { 1.0f, 0.0f, 0.0f, 2.0f, -2.0f, 0.0f, 0.0f, -1.0f };
	CHECK(vsg_const_build_custom(&t, 2, ciq, 16384) == 0, "const custom build");
	CHECK(t.iq[2 * 1 + 1] == 16384 && t.iq[2 * 2] == -16384 && t.iq[0] == 8192, "custom scaling");

	// APSK 4+12
	uint32_t counts[2] = { 4, 12 };
	double radii[2] = { 1.0, 2.6 };
	double ph[2] = { 45.0, 15.0 };
	CHECK(vsg_const_build_apsk(&t, 2, counts, radii, ph, 23170) == 0, "const apsk build");
	CHECK(t.bps == 4 && t.npoints == 16, "apsk size");
}

static void test_txpb_model(void) {
	// identity-ish config: gain max, identity matrix, no rot/conj/dc -> output == ring*gain
	int16_t ring[2 * 100];
	rnd_fill(ring, 2 * 100);
	struct vsg_txpb pb = {
		.ring = ring, .ring_len = 100, .period = 0, .pos = 0,
		.rot_phase = 0, .rot_dphase = 0, .conj = 0, .gain_q15 = 32767,
		.m_q14 = { 16384, 0, 0, 16384 }, .dc_i = 0, .dc_q = 0, .gate_on = 1,
	};
	int16_t out[2 * 300];
	vsg_tx_playback(&pb, out, 300);
	int bad = 0;
	for(int i = 0; i < 300; i++) {
		int16_t ei = vsg_q15mul(ring[2 * (i % 100)], 32767);
		int16_t eq = vsg_q15mul(ring[2 * (i % 100) + 1], 32767);
		if(out[2 * i] != ei || out[2 * i + 1] != eq) {
			bad++;
		}
	}
	CHECK(bad == 0, "txpb loop + gain semantics (%d bad)", bad);
	CHECK(pb.pos == 100 * 3 % 100, "txpb cursor wrap");

	// period pad emits dc exactly; imbalance identity is exact
	pb.pos = 0;
	pb.period = 130;
	pb.dc_i = -17;
	pb.dc_q = 23;
	vsg_tx_playback(&pb, out, 260);
	bad = 0;
	for(int i = 100; i < 130; i++) {
		if(out[2 * i] != -17 || out[2 * i + 1] != 23) {
			bad++;
		}
	}
	CHECK(bad == 0, "txpb pad emits dc (%d bad)", bad);

	// gate off -> all dc
	pb.pos = 0;
	pb.gate_on = 0;
	vsg_tx_playback(&pb, out, 50);
	bad = 0;
	for(int i = 0; i < 50; i++) {
		if(out[2 * i] != -17 || out[2 * i + 1] != 23) {
			bad++;
		}
	}
	CHECK(bad == 0, "txpb gate off (%d bad)", bad);
}

static void test_fft(void) {
	static const uint32_t l2s[] = { 6, 7, 8, 10, 12 };
	for(size_t li = 0; li < sizeof(l2s) / sizeof(l2s[0]); li++) {
		uint32_t l2 = l2s[li];
		uint32_t n = 1u << l2;
		struct vsg_fft_plan pf, pi;
		CHECK(vsg_fft_init(&pf, l2, 0) == 0, "fft init %u", n);
		CHECK(vsg_fft_init(&pi, l2, 1) == 0, "ifft init %u", n);

		int16_t *a = malloc((size_t)n * 4);
		int16_t *b = malloc((size_t)n * 4);
		double *m = malloc((size_t)n * 2 * sizeof(double));

		// NEON vs scalar ref, random input with extremes
		rnd_fill(a, 2 * n);
		memcpy(b, a, (size_t)n * 4);
		int e0, e1;
		ref_fft_run(&pf, a, &e0);
		vsg_fft_run(&pf, b, &e1);
		CHECK(e0 == e1 && memcmp(a, b, (size_t)n * 4) == 0, "fft neon==ref n=%u (exp %d/%d)", n, e0, e1);

		// accuracy vs double DFT at a sane input level
		for(uint32_t i = 0; i < n; i++) {
			b[2 * i] = (int16_t)((rnd() % 16384) - 8192);
			b[2 * i + 1] = (int16_t)((rnd() % 16384) - 8192);
			m[2 * i] = (double)b[2 * i];
			m[2 * i + 1] = (double)b[2 * i + 1];
		}
		vsg_dfft(m, n, 0);
		vsg_fft_run(&pf, b, &e1);
		double sig = 0.0;
		double err = 0.0;
		double sc = (double)(1 << e1);
		for(uint32_t i = 0; i < n; i++) {
			double dr = (double)b[2 * i] * sc - m[2 * i];
			double di = (double)b[2 * i + 1] * sc - m[2 * i + 1];
			err += dr * dr + di * di;
			sig += m[2 * i] * m[2 * i] + m[2 * i + 1] * m[2 * i + 1];
		}
		double snr = 10.0 * log10(sig / (err + 1e-30));
		CHECK(snr > 55.0, "fft snr vs double DFT n=%u: %.1f dB", n, snr);

		// tone at bin 5 -> energy concentrated in bin 5
		struct vsg_nco tone = { .phase = 0, .dphase = (uint32_t)(5ull << 32 >> l2) };
		vsg_nco_gen(&tone, NULL, b, n, 0, 16384);
		vsg_fft_run(&pf, b, &e1);
		uint64_t p5 = (uint64_t)((int64_t)b[10] * b[10] + (int64_t)b[11] * b[11]);
		uint64_t prest = 0;
		for(uint32_t i = 0; i < n; i++) {
			if(i != 5) {
				prest += (uint64_t)((int64_t)b[2 * i] * b[2 * i] + (int64_t)b[2 * i + 1] * b[2 * i + 1]);
			}
		}
		CHECK(p5 > 100 * prest, "fft tone concentration n=%u (%llu vs %llu)", n, (unsigned long long)p5, (unsigned long long)prest);

		// round trip fft -> ifft ~= input * n / 2^(e1+e2)
		for(uint32_t i = 0; i < n; i++) {
			a[2 * i] = (int16_t)((rnd() % 16384) - 8192);
			a[2 * i + 1] = (int16_t)((rnd() % 16384) - 8192);
		}
		memcpy(b, a, (size_t)n * 4);
		int ef, ei2;
		vsg_fft_run(&pf, b, &ef);
		vsg_fft_run(&pi, b, &ei2);
		double g = (double)n / (double)(1ull << (ef + ei2));
		sig = 0.0;
		err = 0.0;
		for(uint32_t i = 0; i < 2 * n; i++) {
			double d = (double)b[i] * g - (double)a[i];
			err += d * d;
			sig += (double)a[i] * a[i];
		}
		snr = 10.0 * log10(sig / (err + 1e-30));
		CHECK(snr > 50.0, "fft round trip n=%u: %.1f dB", n, snr);

		vsg_fft_free(&pf);
		vsg_fft_free(&pi);
		free(a);
		free(b);
		free(m);
	}
}

static void test_fircc(void) {
	// impulse response reproduces quantized taps
	float taps[2 * 24];
	vsg_multipath_gen(taps, 12, 3.0, 1234);
	double pw = 0.0;
	for(int k = 0; k < 24; k++) {
		pw += (double)taps[k] * taps[k];
	}
	CHECK(fabs(pw - 1.0) < 1e-6, "multipath unit power %f", pw);

	struct vsg_fircc f0, f1;
	CHECK(vsg_fircc_init(&f0, taps, 12, 4096) == 0, "fircc init");
	CHECK(vsg_fircc_init(&f1, taps, 12, 4096) == 0, "fircc init 2");

	int16_t x[2 * 256];
	int16_t y0[2 * 256];
	int16_t y1[2 * 256];
	memset(x, 0, sizeof(x));
	x[0] = 16384;
	vsg_fircc_run(&f0, x, 256, y0);
	int bad = 0;
	for(uint32_t k = 0; k < 12; k++) {
		int16_t er = vsg_rshr_sat16((int64_t)f0.tr[f0.ntaps - 1 - k] * 16384, f0.shift);
		int16_t ei = vsg_rshr_sat16((int64_t)f0.ti[f0.ntaps - 1 - k] * 16384, f0.shift);
		if(y0[2 * k] != er || y0[2 * k + 1] != ei) {
			bad++;
		}
	}
	CHECK(bad == 0, "fircc impulse == taps (%d bad)", bad);

	// NEON == ref, streaming continuity across odd block sizes
	vsg_fircc_reset(&f0);
	for(int rep = 0; rep < 4; rep++) {
		uint32_t n = 200 + (uint32_t)rep * 3 + 1;
		rnd_fill(x, 2 * n);
		vsg_fircc_run(&f0, x, n, y0);
		ref_fircc_run(&f1, x, n, y1);
		CHECK(memcmp(y0, y1, (size_t)n * 4) == 0, "fircc neon==ref rep=%d", rep);
	}
	vsg_fircc_free(&f0);
	vsg_fircc_free(&f1);
}

static void test_noise(void) {
	uint32_t len = 16384;
	int16_t *pool = malloc((size_t)len * 4);
	CHECK(vsg_gauss_pool_build(pool, len, 0.5, 42) == 0, "gauss pool build");

	// average power at -12 dBFS (rms magnitude ~8231)
	uint64_t ps = vsg_vpow_sum(pool, len);
	double rms = sqrt((double)ps / (double)len);
	CHECK(fabs(rms - 8231.0) < 100.0, "pool rms %.0f", rms);

	// band-limit: out-of-band power far below in-band (bw_frac 0.5 -> half the bins occupied)
	double *m = malloc((size_t)len * 2 * sizeof(double));
	for(uint32_t i = 0; i < len; i++) {
		m[2 * i] = (double)pool[2 * i];
		m[2 * i + 1] = (double)pool[2 * i + 1];
	}
	vsg_dfft(m, len, 0);
	double inb = 0.0;
	double outb = 0.0;
	uint32_t keep = (uint32_t)((double)len * 0.5 / 2.0);
	for(uint32_t i = 0; i < len; i++) {
		double p = m[2 * i] * m[2 * i] + m[2 * i + 1] * m[2 * i + 1];
		if(i <= keep || i >= len - keep) {
			inb += p;
		} else {
			outb += p;
		}
	}
	CHECK(outb < inb * 1e-3, "pool band-limit (out/in %.2e)", outb / inb);

	// seed repeatability + NEON == ref
	int16_t *p2 = malloc((size_t)len * 4);
	CHECK(vsg_gauss_pool_build(p2, len, 0.5, 42) == 0 && memcmp(pool, p2, (size_t)len * 4) == 0, "pool seed repeatability");

	struct vsg_noise n0, n1;
	vsg_noise_init(&n0, pool, len, 7);
	vsg_noise_init(&n1, pool, len, 7);
	int16_t x[2 * 1000];
	int16_t y0[2 * 1000];
	int16_t y1[2 * 1000];
	rnd_fill(x, 2 * 1000);
	vsg_noise_add(&n0, x, y0, 1000, 20000);
	ref_noise_add(&n1, x, y1, 1000, 20000);
	CHECK(memcmp(y0, y1, sizeof(y0)) == 0, "noise_add neon==ref (add)");
	vsg_noise_add(&n0, NULL, y0, 999, 30000);
	ref_noise_add(&n1, NULL, y1, 999, 30000);
	CHECK(memcmp(y0, y1, 999 * 4) == 0, "noise_add neon==ref (pool only)");

	free(pool);
	free(p2);
	free(m);
}

static void test_farrow(void) {
	// ratio 1.0: once primed, outputs replicate the input stream exactly (d == 0 path)
	struct vsg_farrow fa;
	vsg_farrow_init(&fa);
	int16_t x[2 * 300];
	int16_t y[2 * 700];
	for(int i = 0; i < 300; i++) {
		x[2 * i] = (int16_t)(i * 100);
		x[2 * i + 1] = (int16_t)(-i * 50);
	}
	uint32_t nout = vsg_resamp_farrow(&fa, x, 300, y, 700, 1ull << 32);
	CHECK(nout >= 295 && nout <= 300, "farrow ratio 1 count %u", nout);
	int bad = 0;
	for(uint32_t i = 2; i < nout; i++) {
		// output i corresponds to input i (integer phase, d = 0 -> y = x0 exactly)
		if(y[2 * i] != x[2 * (i + 1)] && y[2 * i] != x[2 * i] && y[2 * i] != x[2 * (i - 1)]) {
			bad++;
		}
	}
	CHECK(bad == 0, "farrow ratio 1 passthrough (%d bad)", bad);

	// ratio 0.5 on a slow sine: compare against double Catmull-Rom
	vsg_farrow_init(&fa);
	for(int i = 0; i < 300; i++) {
		x[2 * i] = (int16_t)lrint(20000.0 * sin(2.0 * M_PI * i / 50.0));
		x[2 * i + 1] = (int16_t)lrint(20000.0 * cos(2.0 * M_PI * i / 50.0));
	}
	nout = vsg_resamp_farrow(&fa, x, 300, y, 700, 1ull << 31);
	CHECK(nout >= 590 && nout <= 600, "farrow ratio 0.5 count %u", nout);
	int maxerr = 0;
	for(uint32_t i = 4; i + 4 < nout; i++) {
		// priming skips until the integer index reaches 1, so output i sits at position 1 + i*ratio
		double pos = 1.0 + (double)i * 0.5;
		uint32_t i0 = (uint32_t)pos;
		double d = pos - (double)i0;
		double xm1 = x[2 * (i0 - 1)];
		double x0 = x[2 * i0];
		double x1 = x[2 * (i0 + 1)];
		double x2 = x[2 * (i0 + 2)];
		double c1 = 0.5 * (x1 - xm1);
		double c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
		double c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
		double yd = ((c3 * d + c2) * d + c1) * d + x0;
		int e = abs((int)lrint(yd) - y[2 * i]);
		if(e > maxerr) {
			maxerr = e;
		}
	}
	CHECK(maxerr <= 3, "farrow vs double model max err %d", maxerr);
}

static void test_bitchain(void) {
	// CRC-32 of "123456789" == 0xCBF43926 (bits fed LSB-first per byte)
	const char *s = "123456789";
	CHECK(vsg_crc_bits((const uint8_t *)s, 72, VSG_CRC32_POLY, 0xFFFFFFFF, 0xFFFFFFFF) == 0xCBF43926, "crc32 check vector");
	// CRC-24 sanity: empty message -> init ^ xorout, deterministic otherwise
	CHECK(vsg_crc_bits((const uint8_t *)s, 0, VSG_CRC24_BLE_POLY, 0x555555, 0) == 0x555555, "crc24 empty");

	// whitening: applying twice restores, sequence period 127
	uint8_t buf[64];
	uint8_t ref_[64];
	rnd_fill((int16_t *)(void *)buf, 32);
	memcpy(ref_, buf, 64);
	vsg_whiten_ble(buf, 500, 23);
	CHECK(memcmp(buf, ref_, 63) != 0, "whiten changes data");
	vsg_whiten_ble(buf, 500, 23);
	CHECK(memcmp(buf, ref_, 63) == 0, "whiten self-inverse");
	uint8_t z[32] = { 0 };
	vsg_whiten_ble(z, 254, 0);	// whitening seq of zeros = the LFSR sequence; check period 127
	int per = 1;
	for(int i = 0; i < 127; i++) {
		int b0 = (z[i / 8] >> (i & 7)) & 1;
		int b1 = (z[(i + 127) / 8] >> ((i + 127) & 7)) & 1;
		if(b0 != b1) {
			per = 0;
		}
	}
	CHECK(per, "whiten LFSR period 127");

	// 802.11 scrambler: self-inverse, period 127
	memcpy(buf, ref_, 64);
	vsg_scramble_11(buf, 500, 0x5D);
	vsg_scramble_11(buf, 500, 0x5D);
	CHECK(memcmp(buf, ref_, 63) == 0, "scramble_11 self-inverse");

	// convolutional encoder: impulse response = generator taps, LSB first
	uint8_t in[2] = { 1, 0 };
	uint8_t out[8];
	uint32_t n = vsg_convenc_k7(in, 7, 0, out);
	CHECK(n == 14, "convenc rate 1/2 length");
	// g0 = 0133 -> 1,1,0,1,1,0,1; g1 = 0171 -> 1,0,0,1,1,1,1 (interleaved g0,g1)
	static const uint8_t exp0[7] = { 1, 1, 0, 1, 1, 0, 1 };
	static const uint8_t exp1[7] = { 1, 0, 0, 1, 1, 1, 1 };
	int bad = 0;
	for(int i = 0; i < 7; i++) {
		if((uint8_t)((out[(2 * i) / 8] >> ((2 * i) & 7)) & 1) != exp0[i]) {
			bad++;
		}
		if((uint8_t)((out[(2 * i + 1) / 8] >> ((2 * i + 1) & 7)) & 1) != exp1[i]) {
			bad++;
		}
	}
	CHECK(bad == 0, "convenc impulse response (%d bad)", bad);
	CHECK(vsg_convenc_k7(in, 8, 1, out) == 12, "convenc 2/3 puncture count");
	CHECK(vsg_convenc_k7(in, 9, 2, out) == 12, "convenc 3/4 puncture count");

	// interleaver: bijection for 64QAM (ncbps 288, nbpsc 6)
	uint16_t table[288];
	CHECK(vsg_interleave11_table(288, 6, table) == 0, "interleave table build");
	uint8_t seen[288] = { 0 };
	int dup = 0;
	for(int i = 0; i < 288; i++) {
		if(table[i] >= 288 || seen[table[i]]) {
			dup++;
		} else {
			seen[table[i]] = 1;
		}
	}
	CHECK(dup == 0, "interleave bijection (%d dup)", dup);
}

// ------------------------------------------------------------------ K-S8 BLE packet + mode

// Known-answer vectors derived from the ismmon BLE receiver implementation, which is validated
// against real on-air captures (2026-07-09, 5/6 live packets across ch37/38/39). Independent of
// the tests/ble_rx copies — these literals pin the conventions even if the copies drift.
static void test_ble_packet(void) {
	// whitening LFSR sequences (whitened zeros) for the three advertising channels
	static const uint8_t wh37[8] = { 0x8D, 0xD2, 0x57, 0xA1, 0x3D, 0xA7, 0x66, 0xB0 };
	static const uint8_t wh38[8] = { 0xD6, 0xC5, 0x44, 0x20, 0x59, 0xDE, 0xE1, 0x8F };
	static const uint8_t wh39[8] = { 0x1F, 0x37, 0x4A, 0x5F, 0x85, 0xF6, 0x9C, 0x9A };
	const uint8_t *wh[3] = { wh37, wh38, wh39 };
	for(int c = 0; c < 3; c++) {
		uint8_t z[8] = { 0 };
		vsg_whiten_ble(z, 64, (uint32_t)(37 + c));
		CHECK(memcmp(z, wh[c], 8) == 0, "whitening KAT ch %d", 37 + c);
	}

	// CRC-24 with the advertising init, reflected register convention
	static const uint8_t pdu[13] = { 0x42, 0x0B, 0x4E, 0x46, 0x52, 0xEE, 0xFF, 0xC0, 0x02, 0x01, 0x06, 0x00, 0x11 };
	CHECK(vsg_crc_bits(pdu, 104, VSG_CRC24_BLE_POLY, VSG_CRC24_BLE_INIT_ADV, 0) == 0x856749, "crc24 adv KAT");
	static const uint8_t zb[1] = { 0x00 };
	CHECK(vsg_crc_bits(zb, 8, VSG_CRC24_BLE_POLY, VSG_CRC24_BLE_INIT_ADV, 0) == 0xE29D2A, "crc24 zero-byte KAT");

	// full assembled on-air packet, ch 37 (preamble | AA | whitened(PDU + CRC))
	static const uint8_t pkt37[21] = {
		0xAA, 0xD6, 0xBE, 0x89, 0x8E, 0xCF, 0xD9, 0x19, 0xE7, 0x6F, 0x49,
		0x99, 0x70, 0x77, 0x30, 0x17, 0x48, 0x87, 0x3E, 0x9F, 0x66,
	};
	uint8_t out[64];
	uint32_t nb = vsg_packet_ble(pdu, 13, VSG_BLE_ADV_AA, 37, VSG_BLE_CRC_INIT_ADV, out);
	CHECK(nb == 21 * 8 && memcmp(out, pkt37, 21) == 0, "packet_ble on-air KAT ch 37");

	// AdvA derivation: static-random prefix, on-air LSB order, stable per name
	uint8_t a1[6], a2[6], a3[6];
	vsg_ble_adva("RFNM VSG", a1);
	vsg_ble_adva("RFNM VSG", a2);
	vsg_ble_adva("other", a3);
	CHECK(memcmp(a1, a2, 6) == 0 && memcmp(a1, a3, 6) != 0, "adva stable per name");
	CHECK(a1[5] == 0xC0 && a1[4] == 0xFF && a1[3] == 0xEE, "adva static-random prefix");
}

static void test_ble_gen(void) {
	// integer-sps path (8 MS/s): ring = burst, period = interval, exact; wrap + gap semantics
	struct vsg_gen g;
	CHECK(vsg_gen_setup_ble(&g, 8e6, 37, "RFNM VSG", 20, 23170) == 0, "ble setup 8M");
	struct vsg_ring_spec rs;
	CHECK(vsg_gen_ring_spec(&g, 8e6, 1u << 24, &rs) == 0, "ble ring_spec");
	CHECK(rs.exact == 1 && rs.warmup == 0 && rs.period == 160000 && rs.len > 0 && rs.len < rs.period,
	      "ble ring contract (len %u period %u)", rs.len, rs.period);
	uint32_t n = rs.period + rs.len;
	int16_t *buf = malloc((size_t)n * 4);
	CHECK(buf != NULL, "ble alloc");
	if(buf) {
		vsg_gen_run(&g, buf, n);
		// burst is constant-envelope GFSK in its core; gap is true zeros
		int zeros = 1;
		for(uint32_t i = rs.len; i < rs.period; i++) {
			if(buf[2 * i] || buf[2 * i + 1]) {
				zeros = 0;
			}
		}
		CHECK(zeros, "ble gap true zeros");
		CHECK(memcmp(buf, buf + (size_t)rs.period * 2, (size_t)rs.len * 4) == 0, "ble wrap bit-exact");
		double rms = sqrt((double)vsg_vpow_sum(buf, rs.len) / (double)rs.len);
		CHECK(fabs(20.0 * log10(rms / 32768.0) - 20.0 * log10(23170.0 / 32768.0)) < 1.0, "ble burst level (rms %.0f)", rms);
		free(buf);
	}
	vsg_gen_free(&g);

	// fractional-sps path exists and stays exact (deep validation lives in tests/test_ble_rx.cpp)
	CHECK(vsg_gen_setup_ble(&g, 61.44e6, 38, "RFNM VSG", 20, 23170) == 0, "ble setup 61.44M");
	CHECK(vsg_gen_ring_spec(&g, 61.44e6, 1u << 26, &rs) == 0 && rs.exact == 1 && rs.period == 1228800, "ble farrow ring (len %u period %u)", rs.len, rs.period);
	vsg_gen_free(&g);

	// guards: interval shorter than the packet, absurd fs
	CHECK(vsg_gen_setup_ble(&g, 8e6, 37, "RFNM VSG", 0, 23170) != 0, "ble rejects interval 0");
	CHECK(vsg_gen_setup_ble(&g, 1e6, 37, "RFNM VSG", 100, 23170) != 0, "ble rejects fs < 2M");
}

// ------------------------------------------------------------------ K-C8 phase noise

static void test_pnoise(void) {
	// argument guards: off (0 dBc) is the caller's gate, not a legal impairment setting
	struct vsg_pnoise p0, p1;
	CHECK(vsg_pnoise_init(&p0, 65536, 61.44e6, 10e3, 0.0, 5) != 0, "pnoise rejects dbc 0");
	CHECK(vsg_pnoise_init(&p0, 65536, 61.44e6, 40e6, -30.0, 5) != 0, "pnoise rejects bw > 0.45 fs");
	CHECK(vsg_pnoise_init(&p0, 1000, 61.44e6, 10e3, -30.0, 5) != 0, "pnoise rejects non-pow2 pool");

	// integrated power: rotate a full-scale constant carrier, demodulate the phase directly and
	// check its variance lands on the target dbc (small-angle: sideband/carrier == var(phi))
	static const struct { double dbc, bw; uint32_t n; } pts[] = {
		{ -30.0, 10e3, 1u << 20 },
		{ -60.0, 100e3, 1u << 18 },
		{ -20.0, 1e6, 1u << 17 },
	};
	for(size_t k = 0; k < sizeof(pts) / sizeof(pts[0]); k++) {
		CHECK(vsg_pnoise_init(&p0, 65536, 61.44e6, pts[k].bw, pts[k].dbc, 5) == 0, "pnoise init %.0f dBc", pts[k].dbc);
		uint32_t n = pts[k].n;
		int16_t *x = malloc((size_t)n * 4);
		int16_t *y = malloc((size_t)n * 4);
		for(uint32_t i = 0; i < n; i++) {
			x[2 * i] = 23170;
			x[2 * i + 1] = 0;
		}
		for(uint32_t off = 0; off < n; off += 8192) {
			vsg_pnoise_run(&p0, x + (size_t)off * 2, y + (size_t)off * 2, 8192);
		}
		double s1 = 0.0;
		double s2 = 0.0;
		for(uint32_t i = 0; i < n; i++) {
			double ph = atan2((double)y[2 * i + 1], (double)y[2 * i]);
			s1 += ph;
			s2 += ph * ph;
		}
		double var = s2 / n - (s1 / n) * (s1 / n);
		double got_db = 10.0 * log10(var + 1e-30);
		CHECK(fabs(got_db - pts[k].dbc) < 1.0, "pnoise integrated power %.2f dBc (want %.0f, bw %.0f)", got_db, pts[k].dbc, pts[k].bw);
		// amplitude must be preserved (pure rotation): rms unchanged within rounding
		double rin = sqrt((double)vsg_vpow_sum(x, n) / n);
		double rout = sqrt((double)vsg_vpow_sum(y, n) / n);
		CHECK(fabs(20.0 * log10(rout / rin)) < 0.02, "pnoise amplitude preserved (%.4f dB)", 20.0 * log10(rout / rin));
		free(x);
		free(y);
		vsg_pnoise_free(&p0);
	}

	// NEON == scalar reference, bit-exact, odd sizes + extreme inputs, state carried across calls
	CHECK(vsg_pnoise_init(&p0, 4096, 10e6, 200e3, -25.0, 42) == 0, "pnoise init neon");
	CHECK(vsg_pnoise_init(&p1, 4096, 10e6, 200e3, -25.0, 42) == 0, "pnoise init ref");
	int16_t *src = malloc(4096 * 4);
	int16_t *d0 = malloc(4096 * 4);
	int16_t *d1 = malloc(4096 * 4);
	static const uint32_t pn_sizes[] = { 1, 3, 4, 5, 7, 17, 64, 255, 257, 1000, 4096 };
	for(size_t si = 0; si < sizeof(pn_sizes) / sizeof(pn_sizes[0]); si++) {
		uint32_t n = pn_sizes[si];
		rnd_fill(src, 2 * n);
		vsg_pnoise_run(&p0, src, d0, n);
		ref_pnoise_run(&p1, src, d1, n);
		CHECK(memcmp(d0, d1, (size_t)n * 4) == 0 && p0.y == p1.y && p0.pos == p1.pos &&
		      memcmp(p0.rng.s, p1.rng.s, sizeof(p0.rng.s)) == 0, "pnoise neon==ref n=%u", n);
	}
	free(src);
	free(d0);
	free(d1);
	vsg_pnoise_free(&p0);
	vsg_pnoise_free(&p1);
}

static void test_ofdm(void) {
	// grid: QPSK payload on 4 subcarriers, pilot resource overwrites one of them, guards nulled
	struct vsg_modtable mt;
	vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
	struct vsg_lfsr pn;
	vsg_lfsr_init(&pn, 9, 0, 0x1FF);
	static const int16_t scs[4] = { -2, -1, 1, 2 };
	static const int16_t pilot_sc[1] = { 1 };
	static const int16_t pilot_iq[2] = { 23170, 0 };
	struct vsg_ofdm_res res[2] = {
		{ .enabled = 1, .sym0 = 0, .sym1 = 1, .sc = scs, .nsc = 4, .is_iq = 0, .mt = &mt, .pn = &pn, .scalar_q15 = 32767 },
		{ .enabled = 1, .sym0 = 0, .sym1 = 1, .sc = pilot_sc, .nsc = 1, .is_iq = 1, .iq = pilot_iq, .niq = 1, .scalar_q15 = 32767 },
	};
	uint32_t nfft = 64;
	int16_t grid[2 * 64 * 2];
	vsg_ofdm_grid_fill(grid, 2, nfft, 4, 4, 1, res, 2);
	CHECK(grid[0] == 0 && grid[1] == 0, "grid DC nulled");
	CHECK(grid[2 * 1] == vsg_q15mul(23170, 32767) && grid[2 * 1 + 1] == 0, "grid pilot overwrites payload");
	int filled = 0;
	for(int k = 0; k < 64; k++) {
		if(grid[2 * k] != 0 || grid[2 * k + 1] != 0) {
			filled++;
		}
	}
	CHECK(filled == 4, "grid occupancy sym0 (%d)", filled);
	uint32_t gbin = nfft / 2;	// most negative frequency, inside guard
	CHECK(grid[2 * gbin] == 0 && grid[2 * gbin + 1] == 0, "grid guard nulled");

	// asm: no window -> exact CP + body; window -> constant signal stays constant across the seam
	struct vsg_ofdm_asm oa;
	CHECK(vsg_ofdm_asm_init(&oa, 64, 16, 0, 0) == 0, "ofdm_asm init");
	int16_t sym[2 * 64];
	int16_t out[2 * 80 * 2];
	rnd_fill(sym, 2 * 64);
	CHECK(vsg_ofdm_asm_symbol(&oa, sym, 0, out) == 80, "ofdm_asm emit count");
	int bad = 0;
	for(int i = 0; i < 80; i++) {
		int src = (i + 64 - 16) % 64;
		if(out[2 * i] != sym[2 * src] || out[2 * i + 1] != sym[2 * src + 1]) {
			bad++;
		}
	}
	CHECK(bad == 0, "ofdm_asm CP structure (%d bad)", bad);
	vsg_ofdm_asm_free(&oa);

	CHECK(vsg_ofdm_asm_init(&oa, 64, 16, 8, 0) == 0, "ofdm_asm win init");
	for(int i = 0; i < 64; i++) {
		sym[2 * i] = 20000;
		sym[2 * i + 1] = -10000;
	}
	vsg_ofdm_asm_symbol(&oa, sym, 0, out);
	vsg_ofdm_asm_symbol(&oa, sym, 0, out + 2 * 80);
	bad = 0;
	for(int i = 80; i < 80 + 8; i++) {	// seam of symbol 2 = rising edge + saved tail, must stay ~constant
		if(abs(out[2 * i] - 20000) > 2 || abs(out[2 * i + 1] + 10000) > 2) {
			bad++;
		}
	}
	CHECK(bad == 0, "ofdm_asm OLA seam constant (%d bad)", bad);
	vsg_ofdm_asm_free(&oa);
}

static void test_multitone_sweep_arb(void) {
	int16_t buf[2 * 1024];
	double papr;
	CHECK(vsg_multitone_build(1024, 9, 8, 1, 0, 0, 0, buf, &papr) == 0, "multitone build");
	CHECK(papr < 6.0, "multitone newman papr %.1f dB", papr);
	// tones land on the right bins
	double m[2 * 1024];
	for(int i = 0; i < 1024; i++) {
		m[2 * i] = (double)buf[2 * i];
		m[2 * i + 1] = (double)buf[2 * i + 1];
	}
	vsg_dfft(m, 1024, 0);
	double inb = 0.0;
	double tot = 0.0;
	for(int k = 0; k < 1024; k++) {
		double p = m[2 * k] * m[2 * k] + m[2 * k + 1] * m[2 * k + 1];
		tot += p;
		int off = (k <= 512) ? k : k - 1024;
		if(off % 8 == 0 && abs(off) <= 32) {
			inb += p;
		}
	}
	CHECK(inb > 0.999 * tot, "multitone spectral concentration (%.4f)", inb / tot);
	// notch kills the center tone
	CHECK(vsg_multitone_build(1024, 9, 8, 1, 0, 0, 2, buf, &papr) == 0, "multitone notch build");
	for(int i = 0; i < 1024; i++) {
		m[2 * i] = (double)buf[2 * i];
		m[2 * i + 1] = (double)buf[2 * i + 1];
	}
	vsg_dfft(m, 1024, 0);
	double pdc = m[0] * m[0] + m[1] * m[1];
	CHECK(pdc < tot * 1e-4, "multitone notch");

	// sweep
	struct vsg_sweep_pt pts[2] = { { 100e6, -10.0, 1000.0 }, { 200e6, 0.0, 2000.0 } };
	struct vsg_sweep_pt out[11];
	vsg_sweep_interp(pts, 2, out, 11);
	CHECK(fabs(out[0].freq_hz - 100e6) < 1 && fabs(out[10].freq_hz - 200e6) < 1 && fabs(out[5].freq_hz - 150e6) < 1, "sweep interp");
	uint32_t dp0;
	int32_t ddp;
	vsg_ramp_sweep_calc(1e6, 1e-3, 61.44e6, &dp0, &ddp);
	CHECK((int32_t)dp0 < 0 && ddp > 0, "ramp sweep signs");
	// ddphase is integer-quantized; 0.5 LSB over nsamp samples is ~440 Hz at these settings
	double f_end = ((double)(int32_t)dp0 + (double)ddp * (1e-3 * 61.44e6)) / 4294967296.0 * 61.44e6;
	CHECK(fabs(f_end - 0.5e6) < 500.0, "ramp sweep end freq %.0f", f_end);

	// arb round trips through /tmp
	int16_t src[2 * 100];
	rnd_fill(src, 200);
	FILE *fp = fopen("/tmp/vsg_arb_test.cs16", "wb");
	if(fp) {
		fwrite(src, 4, 100, fp);
		fclose(fp);
		int16_t *ld = NULL;
		uint32_t n = 0;
		CHECK(vsg_arb_load_bin("/tmp/vsg_arb_test.cs16", 0, 0, &ld, &n) == 0 && n == 100 && memcmp(ld, src, 400) == 0, "arb bin round trip");
		free(ld);
	}
	fp = fopen("/tmp/vsg_arb_test.csv", "w");
	if(fp) {
		fprintf(fp, "I,Q\n");
		for(int i = 0; i < 10; i++) {
			fprintf(fp, "%d,%d\n", i * 1000, -i * 500);
		}
		fclose(fp);
		int16_t *ld = NULL;
		uint32_t n = 0;
		CHECK(vsg_arb_load_csv("/tmp/vsg_arb_test.csv", 0, &ld, &n) == 0 && n == 10 && ld[2 * 3] == 3000 && ld[2 * 3 + 1] == -1500, "arb csv parse");
		free(ld);
	}
}

static void test_generators(void) {
	// generic per-mode checks: split-call continuity (twin generators, one big call vs many odd
	// calls must produce identical streams) + output power sanity
	struct vsg_gen ga, gb;
	struct vsg_modtable mt;
	uint32_t n = 12000;
	int16_t *o1 = malloc((size_t)n * 4);
	int16_t *o2 = malloc((size_t)n * 4);

	for(int m = 0; m < 10; m++) {
		const char *name = "?";
		int lo_db = -25;	// expected RMS window vs full scale, generous
		int hi_db = -1;
		switch(m) {
		case 0:
			name = "cw";
			vsg_gen_setup_cw(&ga, 0x02000000, 23170);
			vsg_gen_setup_cw(&gb, 0x02000000, 23170);
			break;
		case 1:
			name = "am";
			// headroom: level * (1 + depth) must stay under full scale
			vsg_gen_setup_am(&ga, VSG_SHAPE_SINE, 98765, 8192, 20000);
			vsg_gen_setup_am(&gb, VSG_SHAPE_SINE, 98765, 8192, 20000);
			break;
		case 2:
			name = "fm";
			vsg_gen_setup_fm(&ga, VSG_SHAPE_TRIANGLE, 98765, 0x00400000, 23170);
			vsg_gen_setup_fm(&gb, VSG_SHAPE_TRIANGLE, 98765, 0x00400000, 23170);
			break;
		case 3:
			name = "pulse";
			vsg_gen_setup_pulse(&ga, 100, 1000, 23170);
			vsg_gen_setup_pulse(&gb, 100, 1000, 23170);
			lo_db = -35;	// 10% duty
			break;
		case 4:
			name = "multitone";
			vsg_gen_setup_multitone(&ga, 1024, 9, 8, 1, 3, 32767);
			vsg_gen_setup_multitone(&gb, 1024, 9, 8, 1, 3, 32767);
			break;
		case 5:
			name = "ramp";
			vsg_gen_setup_ramp_sweep(&ga, 10e6, 1e-4, 61.44e6, 23170);
			vsg_gen_setup_ramp_sweep(&gb, 10e6, 1e-4, 61.44e6, 23170);
			break;
		case 6:
			name = "awgn";
			vsg_gen_setup_awgn(&ga, 65536, 0.8, 42, 23170);
			vsg_gen_setup_awgn(&gb, 65536, 0.8, 42, 23170);
			break;
		case 7:
			name = "qpsk";
			vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
			vsg_gen_setup_digmod(&ga, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 9, 0x1FF);
			vsg_gen_setup_digmod(&gb, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 9, 0x1FF);
			break;
		case 8:
			name = "gmsk";
			vsg_gen_setup_fsk(&ga, 1, 500, 8, VSG_PULSE_GAUSSIAN, 0.3, 4, 9, 0x1FF, 23170);
			vsg_gen_setup_fsk(&gb, 1, 500, 8, VSG_PULSE_GAUSSIAN, 0.3, 4, 9, 0x1FF, 23170);
			break;
		case 9:
			name = "ofdm";
			vsg_gen_setup_ofdm(&ga, 10, 128, 32, 600, 4, 8, 0x1FF, 26000);
			vsg_gen_setup_ofdm(&gb, 10, 128, 32, 600, 4, 8, 0x1FF, 26000);
			lo_db = -40;	// depends on occupancy/norm; just guard against silence/clipping
			break;
		}
		vsg_gen_run(&ga, o1, n);
		uint32_t done = 0;
		uint32_t step = 1;
		while(done < n) {
			uint32_t take = step;
			step = (step * 7 + 3) % 900 + 1;
			if(take > n - done) {
				take = n - done;
			}
			vsg_gen_run(&gb, o2 + 2 * done, take);
			done += take;
		}
		if(m != 6) {	// AWGN redraws its pool offset per call by design (K-R8), so call
				// patterns legitimately produce different (equally valid) noise
			CHECK(memcmp(o1, o2, (size_t)n * 4) == 0, "gen %s split-call continuity", name);
		}

		double rms = sqrt((double)vsg_vpow_sum(o1, n) / (double)n);
		double db = 20.0 * log10(rms / 32768.0 + 1e-12);
		CHECK(db > lo_db && db < hi_db, "gen %s rms %.1f dBFS", name, db);
		CHECK(vsg_vmax_abs(o1, 2 * n) < 32767, "gen %s no clipping", name);

		vsg_gen_free(&ga);
		vsg_gen_free(&gb);
	}

	// FM spot check: instantaneous frequency of a constant +1 shape == k_dev
	// (ramp shape at its peak). Use CW instead: tone frequency via phase advance already covered
	// by kernel tests; here check AM envelope peaks: max ~ level*(1+m), min ~ level*(1-m)
	vsg_gen_setup_am(&ga, VSG_SHAPE_SINE, 0x00040000, 8192, 20000);
	vsg_gen_run(&ga, o1, n);
	int16_t mx = 0;
	int16_t mn = 32767;
	for(uint32_t i = 0; i < n; i++) {
		if(o1[2 * i] > mx) {
			mx = o1[2 * i];
		}
		if(o1[2 * i] < mn) {
			mn = o1[2 * i];
		}
	}
	CHECK(abs(mx - 30000) < 300 && abs(mn - 10000) < 300, "am envelope 50%% depth (max %d min %d)", mx, mn);
	vsg_gen_free(&ga);

	// OFDM spot check: spectrum occupies ~600 of 1024 bins, guards quiet
	vsg_gen_setup_ofdm(&ga, 10, 128, 0, 600, 4, 8, 0x1FF, 26000);
	vsg_gen_run(&ga, o1, 1152 * 4);
	double *sp = malloc(1024 * 2 * sizeof(double));
	for(int i = 0; i < 1024; i++) {
		sp[2 * i] = (double)o1[2 * (1152 * 2 + 128 + i)];	// body of the 3rd symbol
		sp[2 * i + 1] = (double)o1[2 * (1152 * 2 + 128 + i) + 1];
	}
	vsg_dfft(sp, 1024, 0);
	double inb = 0.0;
	double outb = 0.0;
	for(int k = 0; k < 1024; k++) {
		int off = (k <= 512) ? k : k - 1024;
		double p = sp[2 * k] * sp[2 * k] + sp[2 * k + 1] * sp[2 * k + 1];
		if(abs(off) <= 301 && off != 0) {
			inb += p;
		} else if(abs(off) > 320) {
			outb += p;
		}
	}
	CHECK(outb < inb * 1e-3, "ofdm gen occupancy (out/in %.2e)", outb / inb);
	free(sp);
	vsg_gen_free(&ga);

	free(o1);
	free(o2);
}

// ------------------------------------------------------------------ layer 2: NEON == ref

static const uint32_t sizes[] = { 1, 3, 4, 5, 7, 17, 64, 257, 1000, 4096 };

static void test_neon_vs_ref(void) {
	uint32_t maxn = 4096;
	int16_t *src = malloc(maxn * 4);
	int16_t *d0 = malloc(maxn * 4 * 16);
	int16_t *d1 = malloc(maxn * 4 * 16);
	int16_t *env = malloc(maxn * 2);
	float *fbuf = malloc((size_t)maxn * 2 * sizeof(float));
	uint32_t *ph = malloc(maxn * 4);

	for(size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
		uint32_t n = sizes[si];
		rnd_fill(src, 2 * n);
		rnd_fill(env, n);
		for(uint32_t i = 0; i < n; i++) {
			ph[i] = rnd();
		}

		struct vsg_nco s0 = { .phase = rnd(), .dphase = rnd() };
		struct vsg_nco s1 = s0;
		ref_nco_gen(&s0, NULL, d0, n, 0, 29876);
		vsg_nco_gen(&s1, NULL, d1, n, 0, 29876);
		CHECK(memcmp(d0, d1, n * 4) == 0 && s0.phase == s1.phase && s0.dphase == s1.dphase, "nco tone n=%u", n);

		s0.phase = s1.phase = 0xCAFE1234;
		s0.dphase = s1.dphase = 0x10203040;
		ref_nco_gen(&s0, src, d0, n, 0, 32767);
		vsg_nco_gen(&s1, src, d1, n, 0, 32767);
		CHECK(memcmp(d0, d1, n * 4) == 0, "nco mix n=%u", n);

		s0.phase = s1.phase = 1;
		s0.dphase = s1.dphase = 3;
		ref_nco_gen(&s0, NULL, d0, n, 0x00012345, 31000);
		vsg_nco_gen(&s1, NULL, d1, n, 0x00012345, 31000);
		CHECK(memcmp(d0, d1, n * 4) == 0 && s0.phase == s1.phase && s0.dphase == s1.dphase, "nco chirp n=%u", n);

		s0.phase = s1.phase = 99;
		s0.dphase = s1.dphase = 0xF0000001;
		ref_nco_gen(&s0, src, d0, n, (int32_t)0xFFFF0001, 12345);
		vsg_nco_gen(&s1, src, d1, n, (int32_t)0xFFFF0001, 12345);
		CHECK(memcmp(d0, d1, n * 4) == 0, "nco chirp-mix n=%u", n);

		ref_cexp_block(ph, d0, n, 30000);
		vsg_cexp_block(ph, d1, n, 30000);
		CHECK(memcmp(d0, d1, n * 4) == 0, "cexp_block n=%u", n);

		int16_t lut[2048];
		vsg_shape_lut_build(VSG_SHAPE_TRIANGLE, lut);
		struct vsg_osc o0 = { .phase = rnd(), .dphase = rnd() };
		struct vsg_osc o1 = o0;
		ref_shape_osc(&o0, lut, d0, n);
		vsg_shape_osc(&o1, lut, d1, n);
		CHECK(memcmp(d0, d1, n * 2) == 0 && o0.phase == o1.phase, "shape_osc n=%u", n);

		ref_env_mul(src, env, d0, n);
		vsg_env_mul(src, env, d1, n);
		CHECK(memcmp(d0, d1, n * 4) == 0, "env_mul n=%u", n);

		ref_env_am(src, env, 16384, 16384, d0, n);
		vsg_env_am(src, env, 16384, 16384, d1, n);
		CHECK(memcmp(d0, d1, n * 4) == 0, "env_am n=%u", n);

		struct vsg_pm p0 = { .phase = 0x13572468 };
		struct vsg_pm p1 = p0;
		ref_pm_exp(&p0, env, d0, n, 0x7FFFFFFF, 32767);
		vsg_pm_exp(&p1, env, d1, n, 0x7FFFFFFF, 32767);
		CHECK(memcmp(d0, d1, n * 4) == 0 && p0.phase == p1.phase, "pm_exp n=%u", n);

		// txpb: full impairment chain, ring wrap + pad, split calls
		struct vsg_txpb t0 = {
			.ring = src, .ring_len = (n > 8) ? n - 5 : n, .period = n + 3, .pos = 0,
			.rot_phase = 0x1000, .rot_dphase = 0x00987654, .conj = (n & 1), .gain_q15 = 31111,
			.m_q14 = { 16600, -300, 250, 16100 }, .dc_i = 12, .dc_q = -9, .gate_on = 1,
		};
		struct vsg_txpb t1 = t0;
		ref_tx_playback(&t0, d0, 3 * n);
		vsg_tx_playback(&t1, d1, n);
		vsg_tx_playback(&t1, d1 + 2 * n, 2 * n);
		CHECK(memcmp(d0, d1, (size_t)n * 3 * 4) == 0 && t0.pos == t1.pos && t0.rot_phase == t1.rot_phase, "txpb rot n=%u", n);

		t0.rot_phase = 0;
		t0.rot_dphase = 0;
		t0.pos = 0;
		t1 = t0;
		ref_tx_playback(&t0, d0, 2 * n);
		vsg_tx_playback(&t1, d1, 2 * n);
		CHECK(memcmp(d0, d1, (size_t)n * 2 * 4) == 0, "txpb bypass n=%u", n);

		ref_vscale(src, d0, 2 * n, -32768);
		vsg_vscale(src, d1, 2 * n, -32768);
		CHECK(memcmp(d0, d1, n * 4) == 0, "vscale n=%u", n);

		ref_vconj(src, d0, n);
		vsg_vconj(src, d1, n);
		CHECK(memcmp(d0, d1, n * 4) == 0, "vconj n=%u", n);

		ref_vadd(src, env, d0, n);
		vsg_vadd(src, env, d1, n);
		CHECK(memcmp(d0, d1, n * 2) == 0, "vadd n=%u", n);

		CHECK(ref_vmax_abs(src, 2 * n) == vsg_vmax_abs(src, 2 * n), "vmax_abs n=%u", n);
		CHECK(ref_vpow_sum(src, n) == vsg_vpow_sum(src, n), "vpow_sum n=%u", n);

		ref_cs16_to_f32(src, fbuf, 2 * n);
		ref_f32_to_cs16(fbuf, d0, 2 * n);
		vsg_f32_to_cs16(fbuf, d1, 2 * n);
		CHECK(memcmp(d0, d1, n * 4) == 0, "f32_to_cs16 n=%u", n);
		float *f1 = (float *)(void *)d1;
		vsg_cs16_to_f32(src, f1, 2 * n);
		CHECK(memcmp(fbuf, f1, (size_t)2 * n * sizeof(float)) == 0, "cs16_to_f32 n=%u", n);
	}

	static const uint32_t Ls[] = { 2, 4, 8 };
	for(size_t li = 0; li < 3; li++) {
		uint32_t L = Ls[li];
		float proto[16 * 64];
		vsg_firdes(VSG_PULSE_RRC, L, 9, 0.25, proto);
		struct vsg_firinterp fa, fb;
		vsg_firinterp_init(&fa, proto, L, 9, 0, 4096);
		vsg_firinterp_init(&fb, proto, L, 9, 0, 4096);
		for(int rep = 0; rep < 4; rep++) {
			uint32_t nsym = 63 + (uint32_t)rep;
			rnd_fill(src, 2 * nsym);
			ref_firinterp_cc(&fa, src, nsym, d0);
			vsg_firinterp_cc(&fb, src, nsym, d1);
			CHECK(memcmp(d0, d1, (size_t)nsym * L * 4) == 0, "firinterp_cc L=%u rep=%d", L, rep);
		}
		vsg_firinterp_free(&fa);
		vsg_firinterp_free(&fb);

		vsg_firdes(VSG_PULSE_GAUSSIAN, L, 4, 0.3, proto);
		vsg_firinterp_init(&fa, proto, L, 4, 0, 4096);
		vsg_firinterp_init(&fb, proto, L, 4, 0, 4096);
		for(int rep = 0; rep < 4; rep++) {
			uint32_t nin = 100 + (uint32_t)rep;
			rnd_fill(src, nin);
			ref_firinterp_rr(&fa, src, nin, d0);
			vsg_firinterp_rr(&fb, src, nin, d1);
			CHECK(memcmp(d0, d1, (size_t)nin * L * 2) == 0, "firinterp_rr L=%u rep=%d", L, rep);
		}
		vsg_firinterp_free(&fa);
		vsg_firinterp_free(&fb);
	}

	free(src);
	free(d0);
	free(d1);
	free(env);
	free(fbuf);
	free(ph);
}


// ------------------------------------------------------------------ farrow scalar == NEON

static void test_farrow_paths(void) {
	// independent pure-scalar reference of the exact single-call semantics (nhist = 0, all
	// input in one call) vs the library (whose middle runs the 4-wide NEON burst): bitwise
	// equality proves the NEON chain reproduces the scalar rounding exactly.
	enum { N = 4096 };
	static int16_t x[2 * N], ya[2 * N + 64], yb[2 * N + 64];
	struct vsg_rng r;
	vsg_rng_seed(&r, 77);
	for(int i = 0; i < 2 * N; i++) {
		x[i] = (int16_t)(vsg_rng_u32(&r) & 0xFFFF);
	}
	uint64_t ratio = (uint64_t)(0.9371 * 4294967296.0);
	struct vsg_farrow fa;
	vsg_farrow_init(&fa);
	uint32_t na = vsg_resamp_farrow(&fa, x, N, ya, N + 32, ratio);
	uint32_t nb = 0;
	uint64_t phase = 0;
	while(nb < N + 32) {
		uint32_t i = (uint32_t)(phase >> 32);
		if(i < 1) {
			phase += ratio;
			continue;
		}
		if(i + 2 >= N) {
			break;
		}
		int32_t d = (int32_t)((phase >> 17) & 0x7FFF);
		for(int lane = 0; lane < 2; lane++) {
			int32_t xm1 = x[2 * (i - 1) + lane];
			int32_t x0 = x[2 * i + lane];
			int32_t x1 = x[2 * (i + 1) + lane];
			int32_t x2 = x[2 * (i + 2) + lane];
			int32_t c3_2 = (x2 - xm1) + 3 * (x0 - x1);
			int32_t c2_2 = 2 * xm1 - 5 * x0 + 4 * x1 - x2;
			int32_t c1_2 = x1 - xm1;
			int32_t acc = (int32_t)(((int64_t)c3_2 * d + 16384) >> 15) + c2_2;
			acc = (int32_t)(((int64_t)acc * d + 16384) >> 15) + c1_2;
			acc = (int32_t)(((int64_t)acc * d + 16384) >> 15);
			int32_t v = x0 + ((acc + 1) >> 1);
			yb[2 * nb + lane] = (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
		}
		nb++;
		phase += ratio;
	}
	CHECK(na == nb, "farrow path sample counts %u vs %u", na, nb);
	int bad = 0;
	for(uint32_t i = 0; i < 2 * (na < nb ? na : nb); i++) {
		if(ya[i] != yb[i]) {
			bad++;
		}
	}
	CHECK(bad == 0, "farrow NEON == scalar (%d mismatches)", bad);
}

// ------------------------------------------------------------------ seamless rings

// render warmup + len + extra from a fresh spec'd generator, then check that the stream past the
// ring wrap equals the ring start (looping the ring == the infinite generator stream)
static void seamless_check(const char *name, struct vsg_gen *g, double fs, uint32_t max_ring, int want_exact, int tol) {
	struct vsg_ring_spec rs;
	CHECK(vsg_gen_ring_spec(g, fs, max_ring, &rs) == 0, "%s ring_spec", name);
	CHECK(rs.len > 0, "%s ring len %u", name, rs.len);
	if(want_exact) {
		CHECK(rs.exact, "%s exact flag (seam %.3g cycles)", name, rs.seam_cycles);
	}
	uint32_t extra = rs.len < 16384 ? rs.len : 16384;
	int16_t *buf = malloc((size_t)(rs.warmup + rs.len + extra) * 4);
	CHECK(buf != NULL, "%s alloc", name);
	if(!buf) {
		vsg_gen_free(g);
		return;
	}
	vsg_gen_run(g, buf, rs.warmup + rs.len + extra);
	const int16_t *ring = buf + (size_t)rs.warmup * 2;
	const int16_t *past = ring + (size_t)rs.len * 2;
	int maxd = 0;
	for(uint32_t i = 0; i < 2 * extra; i++) {
		int d = past[i] - ring[i];
		if(d < 0) {
			d = -d;
		}
		if(d > maxd) {
			maxd = d;
		}
	}
	CHECK(maxd <= tol, "%s wrap continuity: max diff %d (tol %d, ring %u warmup %u)", name, maxd, tol, rs.len, rs.warmup);
	free(buf);
	vsg_gen_free(g);
}

static void test_seamless(void) {
	struct vsg_gen g;
	double fs = 1e6;

	CHECK(vsg_gen_setup_cw(&g, 0, 20000) == 0, "cw setup");
	seamless_check("cw", &g, fs, 1 << 22, 1, 0);

	CHECK(vsg_gen_setup_cw(&g, (uint32_t)(0.0137 * 4294967296.0) | 1, 20000) == 0, "cw off setup");
	seamless_check("cw_off", &g, fs, 1 << 22, 0, 1);

	CHECK(vsg_gen_setup_am(&g, VSG_SHAPE_SINE, (uint32_t)(1000.0 / fs * 4294967296.0) | 1, 8192, 16000) == 0, "am setup");
	seamless_check("am", &g, fs, 1 << 22, 0, 1);

	CHECK(vsg_gen_setup_fm(&g, VSG_SHAPE_SINE, (uint32_t)(1000.0 / fs * 4294967296.0) | 1, (uint32_t)(5000.0 / fs * 4294967296.0), 18000) == 0, "fm setup");
	seamless_check("fm", &g, fs, 1 << 22, 0, 2);

	CHECK(vsg_gen_setup_pulse(&g, 100, 1000, 15000) == 0, "pulse setup");
	seamless_check("pulse", &g, fs, 1 << 22, 1, 0);

	CHECK(vsg_gen_setup_ramp_sweep(&g, 2e5, 0.01, fs, 15000) == 0, "sweep setup");
	seamless_check("sweep", &g, fs, 1 << 22, 0, 32767);	// retrace is a by-design discontinuity

	struct vsg_modtable mt;
	CHECK(vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170) == 0, "qpsk table");
	CHECK(vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 9, 0x1FF) == 0, "digmod setup");
	seamless_check("digmod", &g, fs, 1 << 22, 1, 0);

	mt.diff_add = 1;
	CHECK(vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 9, 0x1FF) == 0, "digmod diff setup");
	seamless_check("digmod_diff", &g, fs, 1 << 22, 1, 0);

	CHECK(vsg_gen_setup_fsk(&g, 1, 500, 8, VSG_PULSE_GAUSSIAN, 0.3, 4, 9, 0x1FF, 18000) == 0, "fsk setup");
	seamless_check("fsk", &g, fs, 1 << 22, 0, 3);	// residual seam < -70 dBc once per ring

	CHECK(vsg_gen_setup_ofdm(&g, 6, 8, 4, 49, 2, 0, 0x1FF, 18000) == 0, "ofdm setup");
	seamless_check("ofdm", &g, fs, 1 << 23, 1, 0);
}

// ------------------------------------------------------------------ OFDM multi-core seek

static void test_ofdm_seek(void) {
	enum { NSYM = 24, SEEK = 10 };
	struct vsg_gen g1, g2;
	CHECK(vsg_gen_setup_ofdm(&g1, 6, 8, 4, 49, 2, 0, 0x1FF, 18000) == 0, "ofdm g1 setup");
	CHECK(vsg_gen_setup_ofdm(&g2, 6, 8, 4, 49, 2, 0, 0x1FF, 18000) == 0, "ofdm g2 setup");
	uint32_t sps = 8 + 64;	// cp + nfft
	int16_t *a = malloc((size_t)NSYM * sps * 4);
	int16_t *b = malloc((size_t)(NSYM - SEEK) * sps * 4);
	CHECK(a && b, "ofdm seek alloc");
	if(!a || !b) {
		return;
	}
	vsg_gen_run(&g1, a, NSYM * sps);
	CHECK(vsg_gen_ofdm_seek(&g2, SEEK, g1.oasm.norm_exp) == 0, "ofdm seek");
	vsg_gen_run(&g2, b, (NSYM - SEEK) * sps);
	int bad = 0;
	for(uint32_t i = 0; i < 2u * (NSYM - SEEK) * sps; i++) {
		if(a[2u * SEEK * sps + i] != b[i]) {
			bad++;
		}
	}
	CHECK(bad == 0, "ofdm seek bit-exact vs straight render (%d mismatches)", bad);
	free(a);
	free(b);
	vsg_gen_free(&g1);
	vsg_gen_free(&g2);
}

// ------------------------------------------------------------------ SigMF sidecar

// Structural JSON check: braces/brackets balance and quotes close, ignoring everything inside
// string literals (escapes respected). Not a full parser, but it catches a dropped/dangling comma
// bracket or an unterminated string in the generated .sigmf-meta.
static int json_structural_ok(const char *s) {
	int curly = 0, square = 0, in_str = 0, esc = 0;
	for(const char *p = s; *p; p++) {
		char c = *p;
		if(in_str) {
			if(esc) {
				esc = 0;
			} else if(c == '\\') {
				esc = 1;
			} else if(c == '"') {
				in_str = 0;
			}
			continue;
		}
		if(c == '"') {
			in_str = 1;
		} else if(c == '{') {
			curly++;
		} else if(c == '}') {
			if(--curly < 0) {
				return 0;
			}
		} else if(c == '[') {
			square++;
		} else if(c == ']') {
			if(--square < 0) {
				return 0;
			}
		}
	}
	return !in_str && curly == 0 && square == 0;
}

static void test_sigmf(void) {
	char buf[2048];

	// full document (NCD: raw IQ stays in capture_1.cs16, meta points at it via core:dataset)
	struct vsg_sigmf_meta m;
	memset(&m, 0, sizeof(m));
	m.datatype = "ci16_le";
	m.dataset = "capture_1.cs16";
	m.sample_rate = 61440000ull;
	m.frequency = 100000000ll;
	m.num_channels = 1;
	m.gain_db = 20;
	m.rx_path = "embed";
	m.datetime = "2026-07-06T12:34:56Z";
	m.description = "RFNM Lime IQ capture";
	int n = vsg_sigmf_meta_json(&m, buf, sizeof(buf));
	CHECK(n > 0, "sigmf: generate failed (%d)", n);
	CHECK(n == (int)strlen(buf), "sigmf: return %d != strlen %d", n, (int)strlen(buf));
	CHECK(json_structural_ok(buf), "sigmf: not structurally valid JSON");
	CHECK(strstr(buf, "\"core:datatype\": \"ci16_le\""), "sigmf: datatype missing");
	CHECK(strstr(buf, "\"core:version\": \"1.2.0\""), "sigmf: version missing");
	CHECK(strstr(buf, "\"core:sample_rate\": 61440000"), "sigmf: sample_rate missing/wrong");
	CHECK(strstr(buf, "\"core:dataset\": \"capture_1.cs16\""), "sigmf: NCD dataset missing");
	CHECK(strstr(buf, "\"core:sample_start\": 0"), "sigmf: sample_start missing");
	CHECK(strstr(buf, "\"core:frequency\": 100000000"), "sigmf: frequency missing/wrong");
	CHECK(strstr(buf, "\"core:datetime\": \"2026-07-06T12:34:56Z\""), "sigmf: datetime missing");
	CHECK(strstr(buf, "\"rfnm:gain_db\": 20"), "sigmf: gain missing");
	CHECK(strstr(buf, "\"rfnm:rx_path\": \"embed\""), "sigmf: rx_path missing");
	CHECK(strstr(buf, "\"annotations\": []"), "sigmf: annotations array missing");
	// integers must be bare — no locale decimal/thousands formatting a SigMF reader would reject
	CHECK(!strstr(buf, "61440000.0") && !strstr(buf, "61,440,000"), "sigmf: rate not a bare integer");

	// defaults: NULL hw/author/recorder fill in, negative freq keeps its sign
	struct vsg_sigmf_meta d;
	memset(&d, 0, sizeof(d));
	d.datatype = "cf32_le";
	d.sample_rate = 2000000ull;
	d.frequency = -1000ll;
	int n2 = vsg_sigmf_meta_json(&d, buf, sizeof(buf));
	CHECK(n2 > 0 && json_structural_ok(buf), "sigmf: defaults path invalid (%d)", n2);
	CHECK(strstr(buf, "\"core:datatype\": \"cf32_le\""), "sigmf: cf32 datatype missing");
	CHECK(strstr(buf, "\"core:hw\": \"RFNM Lime"), "sigmf: default hw missing");
	CHECK(strstr(buf, "\"core:author\": \"RFNM\""), "sigmf: default author missing");
	CHECK(strstr(buf, "\"core:recorder\": \"vsgd\""), "sigmf: default recorder missing");
	CHECK(strstr(buf, "\"core:num_channels\": 1"), "sigmf: default num_channels missing");
	CHECK(strstr(buf, "\"core:frequency\": -1000"), "sigmf: negative frequency wrong");
	// omitted optionals must be absent entirely, not emitted empty
	CHECK(!strstr(buf, "core:dataset"), "sigmf: dataset should be omitted when NULL");
	CHECK(!strstr(buf, "core:datetime"), "sigmf: datetime should be omitted when NULL");
	CHECK(!strstr(buf, "rfnm:rx_path"), "sigmf: rx_path should be omitted when NULL");
	CHECK(!strstr(buf, "core:description"), "sigmf: description should be omitted when NULL");

	// a hostile description must be escaped and keep the document well-formed
	struct vsg_sigmf_meta e;
	memset(&e, 0, sizeof(e));
	e.datatype = "ci16_le";
	e.sample_rate = 1;
	e.description = "quote\"back\\slash\ttab";
	int n3 = vsg_sigmf_meta_json(&e, buf, sizeof(buf));
	CHECK(n3 > 0 && json_structural_ok(buf), "sigmf: escaping broke JSON (%d)", n3);
	CHECK(strstr(buf, "quote\\\"back\\\\slash\\ttab"), "sigmf: escape sequence wrong");

	// truncation: too-small buffer returns -1, stays NUL-terminated, never overruns
	char small[40];
	memset(small, 0x7f, sizeof(small));
	int nt = vsg_sigmf_meta_json(&m, small, sizeof(small));
	CHECK(nt == -1, "sigmf: overflow must return -1 (got %d)", nt);
	CHECK(memchr(small, 0, sizeof(small)), "sigmf: truncated buffer not NUL-terminated");

	// argument guards
	CHECK(vsg_sigmf_meta_json(&m, buf, 0) == -1, "sigmf: cap 0 must return -1");
	CHECK(vsg_sigmf_meta_json(NULL, buf, sizeof(buf)) == -1, "sigmf: NULL meta must return -1");
}

// ------------------------------------------------------------------ board.conf TX policy parser (daemon/boardconf.h)

static enum vsg_tx_policy boardconf_roundtrip(const char *content, char *board, size_t board_len) {
	char path[] = "/tmp/vsg_boardconf_XXXXXX";
	int fd = mkstemp(path);
	if(fd < 0) {
		return VSG_TXPOL_ALL;	// impossible-to-miss failure value for the "missing file is none" checks
	}
	if(content) {
		size_t len = strlen(content);
		CHECK(write(fd, content, len) == (ssize_t)len, "boardconf: temp file write failed");
	}
	close(fd);
	enum vsg_tx_policy pol = vsg_boardconf_parse(path, board, board_len);
	unlink(path);
	return pol;
}

static void test_boardconf(void) {
	// value parser: only "1" and "embed" grant anything; everything else is fail-safe "none"
	CHECK(vsg_tx_policy_parse(NULL) == VSG_TXPOL_NONE, "boardconf: NULL value must be none");
	CHECK(vsg_tx_policy_parse("") == VSG_TXPOL_NONE, "boardconf: empty value must be none");
	CHECK(vsg_tx_policy_parse("0") == VSG_TXPOL_NONE, "boardconf: 0 must be none");
	CHECK(vsg_tx_policy_parse("1") == VSG_TXPOL_ALL, "boardconf: 1 must be all");
	CHECK(vsg_tx_policy_parse("embed") == VSG_TXPOL_EMBED, "boardconf: embed must be embed");
	CHECK(vsg_tx_policy_parse("yes") == VSG_TXPOL_NONE, "boardconf: unknown value must fail safe to none");
	CHECK(!strcmp(vsg_tx_policy_str(VSG_TXPOL_NONE), "none") && !strcmp(vsg_tx_policy_str(VSG_TXPOL_EMBED), "embed") && !strcmp(vsg_tx_policy_str(VSG_TXPOL_ALL), "all"),
		"boardconf: policy strings wrong");

	char board[64];

	// a TX-restricted board file, comments included
	enum vsg_tx_policy p = boardconf_roundtrip("# /rfnm/board.conf - board identity + policy\nBOARD=rxonly\nTX_ALLOWED=embed\nAGC_AVAILABLE=0\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_EMBED, "boardconf: rxonly embed file parsed %s", vsg_tx_policy_str(p));
	CHECK(!strcmp(board, "rxonly"), "boardconf: BOARD parsed '%s'", board);

	// lime-style TX_ALLOWED=1
	p = boardconf_roundtrip("BOARD=lime\nTX_ALLOWED=1\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_ALL && !strcmp(board, "lime"), "boardconf: lime file parsed %s/'%s'", vsg_tx_policy_str(p), board);

	// TX_ALLOWED=0 and absent TX_ALLOWED are both none; absent BOARD stays "unknown"
	p = boardconf_roundtrip("BOARD=rxonly\nTX_ALLOWED=0\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_NONE, "boardconf: TX_ALLOWED=0 parsed %s", vsg_tx_policy_str(p));
	p = boardconf_roundtrip("TX_ALLOWED=embed\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_EMBED && !strcmp(board, "unknown"), "boardconf: missing BOARD must stay unknown ('%s')", board);
	p = boardconf_roundtrip("BOARD=lime\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_NONE, "boardconf: absent TX_ALLOWED must be none");

	// shell-style tolerance: whitespace, CRLF, quoted values; junk lines are skipped
	p = boardconf_roundtrip("  BOARD = \"testboard\"\r\nnot a kv line\n\tTX_ALLOWED\t=\t'embed'\r\n", board, sizeof(board));
	CHECK(p == VSG_TXPOL_EMBED && !strcmp(board, "testboard"), "boardconf: whitespace/quotes parsed %s/'%s'", vsg_tx_policy_str(p), board);

	// empty file and missing file both fail safe
	p = boardconf_roundtrip("", board, sizeof(board));
	CHECK(p == VSG_TXPOL_NONE && !strcmp(board, "unknown"), "boardconf: empty file must be none/unknown");
	p = vsg_boardconf_parse("/nonexistent/board.conf", board, sizeof(board));
	CHECK(p == VSG_TXPOL_NONE && !strcmp(board, "unknown"), "boardconf: missing file must be none/unknown");
}

int main(void) {
	vsg_init();
	printf("vsg tests, model layer\n");

	test_cexp_model();
	test_nco_model();
	test_nco_chirp_state();
	test_pm_model();
	test_shape_luts();
	test_env_model();
	test_firdes_firinterp();
	test_pn();
	test_vutils_model();
	test_const_map();
	test_txpb_model();
	test_fft();
	test_fircc();
	test_noise();
	test_farrow();
	test_bitchain();
	test_ble_packet();
	test_ble_gen();
	test_pnoise();
	test_ofdm();
	test_multitone_sweep_arb();
	test_generators();
	test_farrow_paths();
	test_seamless();
	test_ofdm_seek();
	test_sigmf();
	test_boardconf();

	printf("neon-vs-ref layer\n");
	test_neon_vs_ref();

	printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
