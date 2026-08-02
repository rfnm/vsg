// vsg per-kernel throughput bench. Single thread; pin externally (taskset -c 2 ./bench_vsg).
// Reports complex Msamples/s at the kernel OUTPUT and estimated cycles/sample from the current
// cpufreq. Key numbers: firinterp cc L=4 (the spec's >= 60 MS/s gate) and tx_playback on a
// DDR-resident ring (the K-R9 deadline path).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "vsg.h"

#define BLK 4096
#define REPS 4000

static double now_s(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double cpu_hz(void) {
	FILE *fp = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
	if(fp) {
		long khz = 0;
		if(fscanf(fp, "%ld", &khz) == 1 && khz > 0) {
			fclose(fp);
			return (double)khz * 1000.0;
		}
		fclose(fp);
	}
	return 0.0;
}

static double g_hz;
static int16_t g_sink;

static void report(const char *name, double secs, uint64_t out_samples) {
	double msps = (double)out_samples / secs / 1e6;
	if(g_hz > 0.0) {
		printf("%-36s %9.2f MS/s   %6.2f cyc/sample\n", name, msps, g_hz / (msps * 1e6));
	} else {
		printf("%-36s %9.2f MS/s\n", name, msps);
	}
}

int main(void) {
	vsg_init();
	g_hz = cpu_hz();
	printf("vsg bench: block=%d cpufreq=%.0f MHz\n", BLK, g_hz / 1e6);

	int16_t *a = aligned_alloc(16, BLK * 4);
	int16_t *b = aligned_alloc(16, BLK * 4 * 16);
	int16_t *env = aligned_alloc(16, BLK * 2);
	for(int i = 0; i < BLK; i++) {
		a[2 * i] = (int16_t)(i * 131);
		a[2 * i + 1] = (int16_t)(i * 57 - 999);
		env[i] = (int16_t)(8192 + (i & 8191));
	}

	double t0, t1;

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		memcpy(b, a, BLK * 4);
	}
	t1 = now_s();
	report("memcpy cs16 baseline", t1 - t0, (uint64_t)BLK * REPS);

	struct vsg_nco nco = { .phase = 1, .dphase = 0x04000000 };
	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_nco_gen(&nco, NULL, b, BLK, 0, 30000);
	}
	t1 = now_s();
	report("nco_gen tone (K-R1)", t1 - t0, (uint64_t)BLK * REPS);

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_nco_gen(&nco, a, b, BLK, 0, 30000);
	}
	t1 = now_s();
	report("nco_gen mix (K-R1)", t1 - t0, (uint64_t)BLK * REPS);

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_nco_gen(&nco, NULL, b, BLK, 12345, 30000);
	}
	t1 = now_s();
	report("nco_gen chirp (K-R1)", t1 - t0, (uint64_t)BLK * REPS);

	int16_t lut[2048];
	vsg_shape_lut_build(VSG_SHAPE_SINE, lut);
	struct vsg_osc osc = { .phase = 0, .dphase = 98765 };
	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_shape_osc(&osc, lut, env, BLK);
	}
	t1 = now_s();
	report("shape_osc (K-R2)", t1 - t0, (uint64_t)BLK * REPS);

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_env_mul(a, env, b, BLK);
	}
	t1 = now_s();
	report("env_mul (K-R3)", t1 - t0, (uint64_t)BLK * REPS);

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_env_am(a, env, 16384, 8192, b, BLK);
	}
	t1 = now_s();
	report("env_am fused (K-R3)", t1 - t0, (uint64_t)BLK * REPS);

	struct vsg_pm pm = { .phase = 0 };
	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_pm_exp(&pm, env, b, BLK, 0x00800000, 30000);
	}
	t1 = now_s();
	report("pm_exp (K-R4)", t1 - t0, (uint64_t)BLK * REPS);

	// K-R5: the gate. 33-tap-class RRC (span 9) at L=4: output MS/s must beat 60 on one core.
	static const struct { uint32_t L; uint32_t span; } cfgs[] = { { 2, 9 }, { 4, 9 }, { 8, 9 }, { 4, 12 } };
	for(size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); c++) {
		uint32_t L = cfgs[c].L;
		uint32_t span = cfgs[c].span;
		float proto[16 * 64];
		vsg_firdes(VSG_PULSE_RRC, L, span, 0.35, proto);
		struct vsg_firinterp f;
		if(vsg_firinterp_init(&f, proto, L, span, 0, BLK) != 0) {
			printf("firinterp init failed L=%u\n", L);
			continue;
		}
		uint32_t nsym = BLK / L;
		int reps = REPS * 4;
		t0 = now_s();
		for(int r = 0; r < reps; r++) {
			vsg_firinterp_cc(&f, a, nsym, b);
		}
		t1 = now_s();
		char name[64];
		snprintf(name, sizeof(name), "firinterp_cc L=%u span=%u (K-R5)", L, span);
		report(name, t1 - t0, (uint64_t)nsym * L * reps);
		vsg_firinterp_free(&f);
	}

	{
		float proto[16 * 64];
		vsg_firdes(VSG_PULSE_GAUSSIAN, 4, 4, 0.5, proto);
		struct vsg_firinterp f;
		vsg_firinterp_init(&f, proto, 4, 4, 0, BLK);
		uint32_t nin = BLK / 4;
		int reps = REPS * 4;
		t0 = now_s();
		for(int r = 0; r < reps; r++) {
			vsg_firinterp_rr(&f, env, nin, b);
		}
		t1 = now_s();
		report("firinterp_rr L=4 span=4 (K-R5)", t1 - t0, (uint64_t)nin * 4 * reps);
		vsg_firinterp_free(&f);
	}

	// K-S2 map_bits (bit domain, config/fill time)
	{
		struct vsg_modtable mt;
		vsg_const_build(&mt, VSG_CONST_QAM, 6, 23170);
		uint8_t *bits = malloc(BLK);
		for(int i = 0; i < BLK; i++) {
			bits[i] = (uint8_t)(i * 37);
		}
		uint32_t nsym = BLK * 8 / 6;
		int16_t *syms = malloc((size_t)nsym * 4);
		t0 = now_s();
		for(int r = 0; r < REPS; r++) {
			vsg_map_bits(&mt, bits, 0, nsym, NULL, syms);
		}
		t1 = now_s();
		report("map_bits 64QAM (K-S2), Msym/s", t1 - t0, (uint64_t)nsym * REPS);
		free(bits);
		free(syms);
	}

	// K-R9 tx_playback: DDR-resident ring (16M complex = 64 MB, streaming far past L2) and
	// L2-resident ring, rotator on/off
	{
		uint32_t big = 16u * 1024 * 1024;
		int16_t *ring = malloc((size_t)big * 4);
		for(uint32_t i = 0; i < big; i++) {
			ring[2 * i] = (int16_t)(i * 7);
			ring[2 * i + 1] = (int16_t)(i * 13 + 5);
		}
		struct vsg_txpb pb = {
			.ring = ring, .ring_len = big, .period = 0, .pos = 0,
			.rot_phase = 1, .rot_dphase = 0x00123456, .conj = 0, .gain_q15 = 30000,
			.m_q14 = { 16500, -200, 180, 16300 }, .dc_i = 5, .dc_q = -3, .gate_on = 1,
		};
		int reps = REPS / 2;
		t0 = now_s();
		for(int r = 0; r < reps; r++) {
			vsg_tx_playback(&pb, b, BLK);
		}
		t1 = now_s();
		report("tx_playback rot, DDR ring (K-R9)", t1 - t0, (uint64_t)BLK * reps);

		pb.rot_phase = 0;
		pb.rot_dphase = 0;
		t0 = now_s();
		for(int r = 0; r < reps; r++) {
			vsg_tx_playback(&pb, b, BLK);
		}
		t1 = now_s();
		report("tx_playback bypass, DDR ring (K-R9)", t1 - t0, (uint64_t)BLK * reps);

		pb.ring_len = 65536;	// 256 KB: L2-resident
		pb.period = 0;
		pb.pos = 0;
		pb.rot_phase = 1;
		pb.rot_dphase = 0x00123456;
		t0 = now_s();
		for(int r = 0; r < REPS; r++) {
			vsg_tx_playback(&pb, b, BLK);
		}
		t1 = now_s();
		report("tx_playback rot, L2 ring (K-R9)", t1 - t0, (uint64_t)BLK * REPS);
		free(ring);
	}

	// K-R6 fir_cc
	{
		static const uint32_t ccn[] = { 16, 64 };
		for(size_t c = 0; c < 2; c++) {
			float taps[2 * 64];
			vsg_multipath_gen(taps, ccn[c], 1.0, 99);
			struct vsg_fircc f;
			vsg_fircc_init(&f, taps, ccn[c], BLK);
			int reps = REPS;
			t0 = now_s();
			for(int r = 0; r < reps; r++) {
				vsg_fircc_run(&f, a, BLK, b);
			}
			t1 = now_s();
			char name[64];
			snprintf(name, sizeof(name), "fir_cc %u taps (K-R6)", ccn[c]);
			report(name, t1 - t0, (uint64_t)BLK * reps);
			vsg_fircc_free(&f);
		}
	}

	// K-R7 FFT: report both throughput and per-transform time
	{
		static const uint32_t l2s[] = { 8, 10, 12 };
		for(size_t c = 0; c < 3; c++) {
			struct vsg_fft_plan pf;
			vsg_fft_init(&pf, l2s[c], 0);
			uint32_t n = 1u << l2s[c];
			int16_t *fb = aligned_alloc(16, (size_t)n * 4);
			memcpy(fb, a, (size_t)((n < BLK) ? n : BLK) * 4);
			int e;
			int reps = REPS * 4096 / (int)n;
			t0 = now_s();
			for(int r = 0; r < reps; r++) {
				vsg_fft_run(&pf, fb, &e);
			}
			t1 = now_s();
			char name[64];
			snprintf(name, sizeof(name), "fft_i16 %u (K-R7, %.1f us/xform)", n, (t1 - t0) * 1e6 / reps);
			report(name, t1 - t0, (uint64_t)n * reps);
			vsg_fft_free(&pf);
			free(fb);
		}
	}

	// K-R8 noise_add
	{
		uint32_t plen = 262144;
		int16_t *pool = malloc((size_t)plen * 4);
		vsg_gauss_pool_build(pool, plen, 0.8, 5);
		struct vsg_noise ns;
		vsg_noise_init(&ns, pool, plen, 6);
		t0 = now_s();
		for(int r = 0; r < REPS; r++) {
			vsg_noise_add(&ns, a, b, BLK, 8000);
		}
		t1 = now_s();
		report("noise_add x+pool (K-R8)", t1 - t0, (uint64_t)BLK * REPS);
		t0 = now_s();
		for(int r = 0; r < REPS; r++) {
			vsg_noise_add(&ns, NULL, b, BLK, 8000);
		}
		t1 = now_s();
		report("noise_add pool only (K-R8)", t1 - t0, (uint64_t)BLK * REPS);
		free(pool);
	}

	// K-R10 Farrow (scalar), ~1 ppm off unity
	{
		struct vsg_farrow fa;
		vsg_farrow_init(&fa);
		uint64_t ratio = (1ull << 32) + 4295;
		int reps = REPS;
		t0 = now_s();
		uint64_t outs = 0;
		for(int r = 0; r < reps; r++) {
			outs += vsg_resamp_farrow(&fa, a, BLK, b, BLK + 8, ratio);
		}
		t1 = now_s();
		report("resamp_farrow ppm (K-R10)", t1 - t0, outs);
	}

	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		vsg_vscale(a, b, BLK * 2, 29000);
	}
	t1 = now_s();
	report("vscale (K-R11)", t1 - t0, (uint64_t)BLK * REPS);

	uint64_t pw = 0;
	t0 = now_s();
	for(int r = 0; r < REPS; r++) {
		pw += vsg_vpow_sum(a, BLK);
	}
	t1 = now_s();
	g_sink = (int16_t)pw;
	report("vpow_sum (K-R11)", t1 - t0, (uint64_t)BLK * REPS);

	// composite: Digital Mod fill path at L=4 (K-R5 + K-R1 rotate) on one core; in deployment the
	// K-R9 pass runs on its own core
	{
		float proto[16 * 64];
		vsg_firdes(VSG_PULSE_RRC, 4, 9, 0.35, proto);
		struct vsg_firinterp f;
		vsg_firinterp_init(&f, proto, 4, 9, 0, BLK);
		struct vsg_nco rot = { .phase = 0, .dphase = 0x08000000 };
		uint32_t nsym = BLK / 4;
		int reps = REPS * 2;
		t0 = now_s();
		for(int r = 0; r < reps; r++) {
			vsg_firinterp_cc(&f, a, nsym, b);
			vsg_nco_gen(&rot, b, b, BLK, 0, 30000);
		}
		t1 = now_s();
		report("digital-mod chain L=4 (R5+R1)", t1 - t0, (uint64_t)BLK * reps);
		vsg_firinterp_free(&f);
	}

	(void)g_sink;
	free(a);
	free(b);
	free(env);
	return 0;
}
