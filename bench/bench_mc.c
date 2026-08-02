// bench_mc — multi-core scaling bench for the vsg deployment shape.
//   bench_mc [cores] [seconds]     (default cores "1,2,3", 3 s per scenario)
// Scenarios:
//   solo     one QPSK fill chain (K-S1 -> K-S2 -> K-R5 L=4) per listed core, run one at a time
//   fill xN  the same chain on ALL listed cores concurrently (scaling / contention)
//   deploy   K-R9 tx_playback (rot, DDR ring, TX-buffer-sized blocks) on the FIRST listed core
//            while every other listed core runs the fill chain — the production split
//   memcpy   concurrent DDR streaming on all listed cores (bandwidth contention ceiling)
// cpu0 is deliberately not in the default list (IRQ core; dwc3 storms under USB streaming).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include "vsg.h"

#define FILL_SYMS 1024
#define FILL_L 4
#define PB_RING (16u * 1024 * 1024)
#define PB_BLK 20480		// matches the local-transport TX buffer element count
#define MC_SRC (32u * 1024 * 1024)	// bytes, far past L2
#define MC_BLK (64u * 1024)

enum wkind {
	W_FILL = 0,
	W_PLAYBACK = 1,
	W_MEMCPY = 2,
};

struct worker {
	int cpu;
	enum wkind kind;
	uint64_t samples;
	pthread_t th;
};

static atomic_int g_run;	// 0 = arm, 1 = run, 2 = stop
static atomic_int g_ready;

static void *worker_fn(void *arg) {
	struct worker *w = arg;
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(w->cpu, &set);
	pthread_setaffinity_np(pthread_self(), sizeof(set), &set);

	if(w->kind == W_FILL) {
		struct vsg_modtable mt;
		vsg_const_build(&mt, VSG_CONST_PSK, 2, 23170);
		struct vsg_lfsr pn;
		vsg_lfsr_init(&pn, 9, 0, 0x1FF);
		float proto[16 * 64];
		vsg_firdes(VSG_PULSE_RRC, FILL_L, 9, 0.35, proto);
		struct vsg_firinterp fir;
		vsg_firinterp_init(&fir, proto, FILL_L, 9, 0, FILL_SYMS);
		uint8_t *bits = malloc(FILL_SYMS / 4 + 4);
		int16_t *syms = aligned_alloc(16, (size_t)FILL_SYMS * 4);
		int16_t *out = aligned_alloc(16, (size_t)FILL_SYMS * FILL_L * 4);

		atomic_fetch_add(&g_ready, 1);
		while(atomic_load(&g_run) == 0) {
			sched_yield();
		}
		while(atomic_load(&g_run) == 1) {
			vsg_pn_gen(&pn, bits, FILL_SYMS * 2);
			vsg_map_bits(&mt, bits, 0, FILL_SYMS, NULL, syms);
			vsg_firinterp_cc(&fir, syms, FILL_SYMS, out);
			w->samples += FILL_SYMS * FILL_L;
		}
		vsg_firinterp_free(&fir);
		free(bits);
		free(syms);
		free(out);
	} else if(w->kind == W_PLAYBACK) {
		int16_t *ring = malloc((size_t)PB_RING * 4);
		struct vsg_nco nco = { 1, 0x02000000 };
		vsg_nco_gen(&nco, NULL, ring, PB_RING, 0, 23170);
		int16_t *dst = aligned_alloc(16, (size_t)PB_BLK * 4);
		struct vsg_txpb pb = {};
		pb.ring = ring;
		pb.ring_len = PB_RING;
		pb.gain_q15 = 30000;
		pb.rot_phase = 1;
		pb.rot_dphase = 0x00123456;
		pb.m_q14[0] = 16500;
		pb.m_q14[1] = -200;
		pb.m_q14[2] = 180;
		pb.m_q14[3] = 16300;
		pb.dc_i = 5;
		pb.dc_q = -3;
		pb.gate_on = 1;

		atomic_fetch_add(&g_ready, 1);
		while(atomic_load(&g_run) == 0) {
			sched_yield();
		}
		while(atomic_load(&g_run) == 1) {
			vsg_tx_playback(&pb, dst, PB_BLK);
			w->samples += PB_BLK;
		}
		free(ring);
		free(dst);
	} else {
		uint8_t *src = malloc(MC_SRC);
		uint8_t *dst = aligned_alloc(64, MC_BLK);
		memset(src, 0x5A, MC_SRC);
		uint32_t off = 0;

		atomic_fetch_add(&g_ready, 1);
		while(atomic_load(&g_run) == 0) {
			sched_yield();
		}
		while(atomic_load(&g_run) == 1) {
			memcpy(dst, src + off, MC_BLK);
			off += MC_BLK;
			if(off >= MC_SRC) {
				off = 0;
			}
			w->samples += MC_BLK / 4;	// count cs16 samples for a uniform unit
		}
		free(src);
		free(dst);
	}
	return NULL;
}

static const char *kname(enum wkind k) {
	return (k == W_FILL) ? "fill" : (k == W_PLAYBACK) ? "K-R9" : "memcpy";
}

static void run_scenario(const char *name, struct worker *ws, int n, int secs) {
	atomic_store(&g_run, 0);
	atomic_store(&g_ready, 0);
	for(int i = 0; i < n; i++) {
		ws[i].samples = 0;
		pthread_create(&ws[i].th, NULL, worker_fn, &ws[i]);
	}
	while(atomic_load(&g_ready) < n) {
		usleep(1000);
	}
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
	atomic_store(&g_run, 1);
	sleep(secs);
	atomic_store(&g_run, 2);
	clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
	double el = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

	double total = 0;
	printf("%-28s", name);
	for(int i = 0; i < n; i++) {
		pthread_join(ws[i].th, NULL);
		double msps = (double)ws[i].samples / el / 1e6;
		total += msps;
		printf("  cpu%d %s %7.2f", ws[i].cpu, kname(ws[i].kind), msps);
	}
	printf("  | total %7.2f MS/s\n", total);
}

int main(int argc, char **argv) {
	const char *corelist = (argc > 1) ? argv[1] : "1,2,3";
	int secs = (argc > 2) ? atoi(argv[2]) : 3;

	vsg_init();

	int cores[4];
	int ncores = 0;
	char tmp[64];
	snprintf(tmp, sizeof(tmp), "%s", corelist);
	for(char *tok = strtok(tmp, ","); tok && ncores < 4; tok = strtok(NULL, ",")) {
		cores[ncores++] = atoi(tok);
	}
	if(ncores < 1) {
		printf("bad core list\n");
		return 1;
	}
	printf("bench_mc: cores %s, %d s/scenario, fill = PN9->QPSK->RRC L=%d span 9 (output MS/s)\n", corelist, secs, FILL_L);

	struct worker ws[4];

	// solo sweep
	for(int i = 0; i < ncores; i++) {
		ws[0].cpu = cores[i];
		ws[0].kind = W_FILL;
		char name[32];
		snprintf(name, sizeof(name), "solo fill cpu%d", cores[i]);
		run_scenario(name, ws, 1, secs);
	}

	// concurrent fill on all listed cores
	for(int i = 0; i < ncores; i++) {
		ws[i].cpu = cores[i];
		ws[i].kind = W_FILL;
	}
	char name[64];
	snprintf(name, sizeof(name), "concurrent fill x%d", ncores);
	run_scenario(name, ws, ncores, secs);

	// deployment shape: playback on first core, fill on the rest
	if(ncores >= 2) {
		ws[0].cpu = cores[0];
		ws[0].kind = W_PLAYBACK;
		for(int i = 1; i < ncores; i++) {
			ws[i].cpu = cores[i];
			ws[i].kind = W_FILL;
		}
		run_scenario("deploy: K-R9 + fills", ws, ncores, secs);
	}

	// DDR contention ceiling
	for(int i = 0; i < ncores; i++) {
		ws[i].cpu = cores[i];
		ws[i].kind = W_MEMCPY;
	}
	snprintf(name, sizeof(name), "concurrent memcpy x%d", ncores);
	run_scenario(name, ws, ncores, secs);

	return 0;
}
