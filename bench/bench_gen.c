// bench_gen — throughput of the actual VSG generator modes (spec §5 chains), one core.
// This is the number that matters per mode: baseband MS/s a single fill core can render.
// Real-time verdict is against the proven 61.44 MS/s transport pace (or your mode's rate).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "vsg.h"
#include "vsg_modes.h"

#define BLK 4096
#define SECS 2.0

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

static void bench_gen(const char *name, struct vsg_gen *g) {
	static int16_t out[2 * BLK];
	// warmup
	vsg_gen_run(g, out, BLK);
	double t0 = now_s();
	double t1 = t0;
	uint64_t n = 0;
	while(t1 - t0 < SECS) {
		for(int r = 0; r < 32; r++) {
			vsg_gen_run(g, out, BLK);
			n += BLK;
		}
		t1 = now_s();
	}
	double msps = (double)n / (t1 - t0) / 1e6;
	if(g_hz > 0.0) {
		printf("%-44s %9.2f MS/s   %6.2f cyc/sample\n", name, msps, g_hz / (msps * 1e6));
	} else {
		printf("%-44s %9.2f MS/s\n", name, msps);
	}
	vsg_gen_free(g);
}

int main(void) {
	vsg_init();
	g_hz = cpu_hz();
	printf("vsg generator bench: block=%d cpufreq=%.0f MHz (baseband MS/s per one fill core)\n", BLK, g_hz / 1e6);

	struct vsg_gen g;
	struct vsg_modtable mt;

	vsg_gen_setup_cw(&g, 0x02000000, 23170);
	bench_gen("CW", &g);

	vsg_gen_setup_am(&g, VSG_SHAPE_SINE, 98765, 8192, 20000);
	bench_gen("AM sine 50%", &g);

	vsg_gen_setup_fm(&g, VSG_SHAPE_SINE, 98765, 0x00500000, 23170);
	bench_gen("FM sine", &g);

	vsg_gen_setup_pulse(&g, 615, 6150, 23170);
	bench_gen("Pulse 10us/100us @61.44M", &g);

	vsg_gen_setup_multitone(&g, 4096, 65, 16, 1, 0, 32767);
	bench_gen("Multitone 65 tones (loop)", &g);

	vsg_gen_setup_ramp_sweep(&g, 10e6, 1e-3, 61.44e6, 23170);
	bench_gen("Ramp sweep 10 MHz / 1 ms", &g);

	vsg_gen_setup_awgn(&g, 262144, 0.8, 42, 23170);
	bench_gen("AWGN bw 0.8", &g);

	vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
	vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 9, 0x1FF);
	bench_gen("QPSK RRC.35 L=4 (15.36 Msym/s @61.44M)", &g);

	vsg_const_build(&mt, VSG_CONST_QAM, 4, 23170);
	vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.35, 9, 4, 0, 15, 0x1FF);
	bench_gen("16QAM RRC.35 L=4", &g);

	vsg_const_build(&mt, VSG_CONST_QAM, 6, 23170);
	vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_RRC, 0.25, 9, 8, 0, 15, 0x1FF);
	bench_gen("64QAM RRC.25 L=8", &g);

	vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
	vsg_gen_setup_digmod(&g, &mt, VSG_PULSE_HALFSINE, 0.0, 2, 4, 1, 9, 0x1FF);
	bench_gen("OQPSK half-sine L=4 (MSK-class)", &g);

	vsg_gen_setup_fsk(&g, 1, 500, 8, VSG_PULSE_GAUSSIAN, 0.3, 4, 9, 0x1FF, 23170);
	bench_gen("GMSK BT=0.3 L=8", &g);

	vsg_gen_setup_fsk(&g, 2, 350, 4, VSG_PULSE_RECT, 0.0, 1, 15, 0x1FF, 23170);
	bench_gen("4FSK rect L=4", &g);

	vsg_gen_setup_ofdm(&g, 10, 128, 32, 600, 4, 8, 0x1FF, 26000);
	bench_gen("OFDM 1024fft 600sc 16QAM cp128", &g);

	vsg_gen_setup_ofdm(&g, 12, 512, 128, 2400, 4, 8, 0x1FF, 26000);
	bench_gen("OFDM 4096fft 2400sc 16QAM cp512", &g);

	vsg_gen_setup_ofdm(&g, 6, 16, 4, 52, 4, 13, 0x5D, 26000);
	bench_gen("OFDM 64fft 52sc 16QAM (802.11a-shape)", &g);

	int16_t *arb = malloc((size_t)1000000 * 4);
	struct vsg_nco tone = { 0, 0x01000000 };
	vsg_nco_gen(&tone, NULL, arb, 1000000, 0, 23170);
	vsg_gen_setup_arb(&g, arb, 1000000);
	bench_gen("ARB loop 1M samples (DDR)", &g);
	free(arb);

	return 0;
}
