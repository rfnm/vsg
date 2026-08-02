// Golden-vector regression: renders every generator mode with pinned parameters/seeds and
// compares spectral descriptors (rms, peak bin, occupied bandwidth, out-of-band floor) against
// tests/golden_ref.h. Catches DSP regressions off-board (qemu) without any RF.
// "--gen" prints a fresh golden_ref.h to stdout (use only after an INTENDED waveform change).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "vsg.h"
#include "vsg_modes.h"
#include "../src/vsg_internal.h"

#define NSAMP 262144u
#define NFFT 8192u
#define NBIN (NFFT)

struct gdesc {
	const char *name;
	double rms_db;		// total rms, dBFS
	double peak_db;		// strongest PSD bin, dB rel full-scale-ish (relative scale, stable)
	double peak_frac;	// strongest bin frequency, fraction of fs (-0.5..0.5)
	double obw99_frac;	// 99% occupied bandwidth, fraction of fs
	double oob_db;		// median PSD outside 1.5x obw, dB below peak
};

static void psd_of(const int16_t *x, uint32_t n, double *psd /* NBIN */) {
	static double work[2 * NFFT];
	static double acc[NFFT];
	memset(acc, 0, sizeof(acc));
	uint32_t nwin = n / NFFT;
	if(nwin > 16) {
		nwin = 16;
	}
	for(uint32_t w = 0; w < nwin; w++) {
		const int16_t *seg = x + (size_t)w * NFFT * 2;
		for(uint32_t i = 0; i < NFFT; i++) {
			double hann = 0.5 * (1.0 - cos(2.0 * M_PI * i / (NFFT - 1.0)));
			work[2 * i] = seg[2 * i] * hann;
			work[2 * i + 1] = seg[2 * i + 1] * hann;
		}
		vsg_dfft(work, NFFT, 0);
		for(uint32_t i = 0; i < NFFT; i++) {
			acc[i] += work[2 * i] * work[2 * i] + work[2 * i + 1] * work[2 * i + 1];
		}
	}
	// fftshift into psd
	for(uint32_t i = 0; i < NFFT; i++) {
		psd[i] = acc[(i + NFFT / 2) & (NFFT - 1)] / (double)(nwin ? nwin : 1);
	}
}

static void describe(const char *name, const int16_t *x, uint32_t n, struct gdesc *d) {
	static double psd[NBIN];
	d->name = name;
	double p = 0.0;
	for(uint32_t i = 0; i < 2 * n; i++) {
		p += (double)x[i] * x[i];
	}
	d->rms_db = 10.0 * log10(p / (2.0 * n) / (32768.0 * 32768.0) + 1e-20);
	psd_of(x, n, psd);
	double total = 0.0;
	double peak = 0.0;
	uint32_t pki = 0;
	for(uint32_t i = 0; i < NBIN; i++) {
		total += psd[i];
		if(psd[i] > peak) {
			peak = psd[i];
			pki = i;
		}
	}
	d->peak_db = 10.0 * log10(peak + 1e-20) - 10.0 * log10((double)NFFT * NFFT * 32768.0 * 32768.0 / 16.0);
	d->peak_frac = ((double)pki - NBIN / 2.0) / (double)NBIN;
	// obw99 grown outward from the power centroid
	double cen = 0.0;
	for(uint32_t i = 0; i < NBIN; i++) {
		cen += psd[i] * i;
	}
	uint32_t ci = (uint32_t)(cen / (total + 1e-20));
	uint32_t lo = ci;
	uint32_t hi = ci;
	double inb = psd[ci];
	while(inb < 0.99 * total && (lo > 0 || hi < NBIN - 1)) {
		double pl = lo > 0 ? psd[lo - 1] : -1.0;
		double ph = hi < NBIN - 1 ? psd[hi + 1] : -1.0;
		if(pl >= ph) {
			inb += psd[--lo];
		} else {
			inb += psd[++hi];
		}
	}
	d->obw99_frac = (double)(hi - lo + 1) / (double)NBIN;
	// out-of-band floor: median PSD beyond 1.5x the obw span around the centroid
	uint32_t span = hi - lo + 1;
	uint32_t glo = lo > span / 2 ? lo - span / 2 : 0;
	uint32_t ghi = hi + span / 2 < NBIN - 1 ? hi + span / 2 : NBIN - 1;
	static double oob[NBIN];
	uint32_t no = 0;
	for(uint32_t i = 0; i < NBIN; i++) {
		if(i < glo || i > ghi) {
			oob[no++] = psd[i];
		}
	}
	if(no) {
		// median by nth-ish selection (sort is fine at this size)
		for(uint32_t a = 0; a < no; a++) {
			for(uint32_t b = a + 1; b < no; b++) {
				if(oob[b] < oob[a]) {
					double t = oob[a];
					oob[a] = oob[b];
					oob[b] = t;
				}
			}
			if(a > no / 2 + 1) {
				break;
			}
		}
		d->oob_db = 10.0 * log10(peak + 1e-20) - 10.0 * log10(oob[no / 2] + 1e-20);
	} else {
		d->oob_db = 0.0;
	}
}

static int g_fail;
static int g_pass;
static int g_genmode;

static void check_field(const char *mode, const char *field, double got, double want, double tol) {
	if(fabs(got - want) <= tol) {
		g_pass++;
	} else {
		g_fail++;
		printf("FAIL %s.%s: got %.4f want %.4f (tol %.4f)\n", mode, field, got, want, tol);
	}
}

static void emit_or_check(const struct gdesc *d, const struct gdesc *ref, int nref) {
	if(g_genmode) {
		printf("\t{ \"%s\", %.4f, %.4f, %.6f, %.6f, %.4f },\n", d->name, d->rms_db, d->peak_db, d->peak_frac, d->obw99_frac, d->oob_db);
		return;
	}
	for(int i = 0; i < nref; i++) {
		if(strcmp(ref[i].name, d->name)) {
			continue;
		}
		check_field(d->name, "rms_db", d->rms_db, ref[i].rms_db, 0.3);
		check_field(d->name, "peak_db", d->peak_db, ref[i].peak_db, 1.0);
		check_field(d->name, "peak_frac", d->peak_frac, ref[i].peak_frac, 0.0007);	// +-5 bins
		check_field(d->name, "obw99_frac", d->obw99_frac, ref[i].obw99_frac, 0.02);
		check_field(d->name, "oob_db", d->oob_db, ref[i].oob_db, 4.0);
		return;
	}
	g_fail++;
	printf("FAIL %s: no golden reference (run make golden-gen)\n", d->name);
}

#include "golden_ref.h"

int main(int argc, char **argv) {
	g_genmode = argc > 1 && !strcmp(argv[1], "--gen");
	vsg_init();
	static int16_t buf[2 * NSAMP];
	struct vsg_gen g;
	struct gdesc d;
	double fs = 61.44e6;

	if(g_genmode) {
		printf("// generated by build/golden --gen; regenerate via make golden-gen after INTENDED waveform changes\n");
		printf("static const struct gdesc golden_ref[] = {\n");
	}

#define RUN(nm, setup) do { \
		if((setup) == 0) { \
			vsg_gen_run(&g, buf, NSAMP); \
			describe(nm, buf, NSAMP, &d); \
			emit_or_check(&d, golden_ref, (int)(sizeof(golden_ref) / sizeof(golden_ref[0]))); \
			vsg_gen_free(&g); \
		} else { \
			if(!g_genmode) { g_fail++; } \
			printf(g_genmode ? "// %s: setup failed\n" : "FAIL %s: setup failed\n", nm); \
		} \
	} while(0)

	RUN("cw", vsg_gen_setup_cw(&g, (uint32_t)llrint(5e6 / fs * 4294967296.0), 23170));
	RUN("am", vsg_gen_setup_am(&g, VSG_SHAPE_SINE, (uint32_t)llrint(100e3 / fs * 4294967296.0), 8192, 16000));
	RUN("fm", vsg_gen_setup_fm(&g, VSG_SHAPE_SINE, (uint32_t)llrint(100e3 / fs * 4294967296.0), (uint32_t)llrint(500e3 / fs * 4294967296.0), 23170));
	RUN("pulse", vsg_gen_setup_pulse(&g, 614, 6144, 23170));
	RUN("multitone", vsg_gen_setup_multitone(&g, 4096, 9, 32, 1, 1234, 23170));
	RUN("sweep", vsg_gen_setup_ramp_sweep(&g, 10e6, 0.001, fs, 23170));
	RUN("awgn", vsg_gen_setup_awgn(&g, 262144, 0.5, 42, 23170));
	{
		struct vsg_modtable mt;
		vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
		RUN("qpsk", vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 15, 0x1FF));
	}
	{
		struct vsg_modtable mt;
		vsg_const_build(&mt, VSG_CONST_QAM, 4, 23170);
		RUN("qam16", vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.25, 9, 8, 0, 15, 0x1FF));
	}
	RUN("gmsk", vsg_gen_setup_fsk(&g, 1, 500, 8, VSG_PULSE_GAUSSIAN, 0.3, 4, 15, 0x1FF, 23170));
	RUN("ofdm", vsg_gen_setup_ofdm(&g, 10, 128, 32, 600, 4, 8, 0x1FF, 23170));

	// K-S8 BLE beacon: describe the packet burst only (the ring); the interval gap is silence
	// played as K-R9 zero pad and would otherwise dominate every descriptor.
	{
		struct vsg_ring_spec rsb;
		if(vsg_gen_setup_ble(&g, fs, 37, "RFNM VSG", 100, 23170) == 0 && vsg_gen_ring_spec(&g, fs, 1u << 26, &rsb) == 0) {
			uint32_t nb = rsb.len < NSAMP ? rsb.len : NSAMP;
			vsg_gen_run(&g, buf, nb);
			describe("ble37", buf, nb, &d);
			emit_or_check(&d, golden_ref, (int)(sizeof(golden_ref) / sizeof(golden_ref[0])));
			vsg_gen_free(&g);
		} else {
			if(!g_genmode) {
				g_fail++;
			}
			printf(g_genmode ? "// ble37: setup failed\n" : "FAIL ble37: setup failed\n");
		}
	}

	// K-C8 phase noise: CW carrier through the impairment pass (obw/oob pin the -30 dBc /
	// 100 kHz single-pole skirt; the integrated-power precision check lives in test_vsg).
	{
		struct vsg_pnoise pn;
		if(vsg_gen_setup_cw(&g, (uint32_t)llrint(5e6 / fs * 4294967296.0), 23170) == 0 && vsg_pnoise_init(&pn, 65536, fs, 100e3, -30.0, 7) == 0) {
			vsg_gen_run(&g, buf, NSAMP);
			vsg_pnoise_run(&pn, buf, buf, NSAMP);
			describe("cw_pn30", buf, NSAMP, &d);
			emit_or_check(&d, golden_ref, (int)(sizeof(golden_ref) / sizeof(golden_ref[0])));
			vsg_pnoise_free(&pn);
			vsg_gen_free(&g);
		} else {
			if(!g_genmode) {
				g_fail++;
			}
			printf(g_genmode ? "// cw_pn30: setup failed\n" : "FAIL cw_pn30: setup failed\n");
		}
	}

	if(g_genmode) {
		printf("};\n");
		return 0;
	}
	printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
