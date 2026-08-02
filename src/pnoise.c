// K-C8 phase_noise — multiplicative phase-noise impairment (spec §4 K-C8, simplified to a
// single-pole profile): white Gaussian pool -> one-pole lowpass at bw_hz -> fixed-point scale to
// the target integrated DSB phase power (dbc) -> phase rotation through the shared cexp LUT.
// The IIR is a strict per-sample dependency and runs scalar (like K-R4's integrator); the
// rotation back-end runs on the 4-wide NEON cexp core in chunks. tests/ref.c mirrors the exact
// per-sample semantics and the suite enforces bit-equality.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

#define VSG_PN_SIGMA 8192.0	// pool std dev in counts (4 sigma to int16 clip; loss accounted below)
#define VSG_PN_CHUNK 256

int vsg_pnoise_init(struct vsg_pnoise *st, uint32_t pool_len, double fs, double bw_hz, double dbc, uint32_t seed) {
	if(pool_len < 1024 || (pool_len & (pool_len - 1)) || fs <= 0.0 || bw_hz < 1.0 || bw_hz > 0.45 * fs || dbc < -100.0 || dbc > -10.0) {
		return -1;
	}
	memset(st, 0, sizeof(*st));
	st->pool = malloc((size_t)pool_len * sizeof(int16_t));
	if(!st->pool) {
		return -1;
	}
	st->len = pool_len;
	struct vsg_rng rng;
	vsg_rng_seed(&rng, seed);
	for(uint32_t i = 0; i < pool_len; i += 2) {
		// Box-Muller pair (config time, double)
		double u1 = ((double)vsg_rng_u32(&rng) + 1.0) / 4294967296.0;
		double u2 = (double)vsg_rng_u32(&rng) / 4294967296.0;
		double m = sqrt(-2.0 * log(u1)) * VSG_PN_SIGMA;
		st->pool[i] = vsg_sat16((int32_t)lrint(m * cos(2.0 * M_PI * u2)));
		st->pool[i + 1] = vsg_sat16((int32_t)lrint(m * sin(2.0 * M_PI * u2)));
	}
	double ss = 0.0;
	for(uint32_t i = 0; i < pool_len; i++) {
		ss += (double)st->pool[i] * st->pool[i];
	}
	double a = 1.0 - exp(-2.0 * M_PI * bw_hz / fs);
	if(a * 2147483648.0 < 1.0) {
		st->alpha_q31 = 1;
	} else if(a >= 0.9999999995) {
		st->alpha_q31 = 2147483647u;
	} else {
		st->alpha_q31 = (uint32_t)llrint(a * 2147483648.0);
	}
	a = (double)st->alpha_q31 / 2147483648.0;
	// exact filtered-state std in Q15 pool counts (the pool std is measured post-quantization, so
	// clipping/rounding are already in): var(y) = var(w) * a / (2 - a) for y' = y + a*(w - y)
	double sig_y = sqrt(ss / (double)pool_len) * 32768.0 * sqrt(a / (2.0 - a));
	// target integrated DSB phase power 10^(dbc/10) rad^2 -> std in uint32 phase turns
	double sig_ph = pow(10.0, dbc / 20.0) / (2.0 * M_PI) * 4294967296.0;
	st->g_q24 = (int64_t)llrint(sig_ph / sig_y * 16777216.0);
	vsg_rng_seed(&st->rng, seed + 1);
	return 0;
}

void vsg_pnoise_free(struct vsg_pnoise *st) {
	free(st->pool);
	memset(st, 0, sizeof(*st));
}

// Exact per-sample chain (mirrored by tests/ref.c):
//   w = pool[pos]; pos = (pos + 1) & (len - 1)		(offset re-drawn once per call, K-R8 style)
//   y += (alpha_q31 * ((w << 15) - y) + 2^30) >> 31	(int64 one-pole, rounded shift: no DC drift)
//   ph = (uint32)((y * g_q24) >> 24)			(uint32 phase turns, wraps mod 2*pi)
//   dst = x * cexp(ph)					(K-R1 mix rounding, unity rotation gain)
void vsg_pnoise_run(struct vsg_pnoise *st, const int16_t *x, int16_t *dst, uint32_t n) {
	uint32_t phbuf[VSG_PN_CHUNK];
	uint32_t mask = st->len - 1;
	uint32_t pos = vsg_rng_u32(&st->rng) & mask;
	int64_t y = st->y;
	uint32_t done = 0;

	while(done < n) {
		uint32_t cnt = n - done;
		if(cnt > VSG_PN_CHUNK) {
			cnt = VSG_PN_CHUNK;
		}
		for(uint32_t i = 0; i < cnt; i++) {
			int64_t d = ((int64_t)st->pool[pos] << 15) - y;
			pos = (pos + 1) & mask;
			y += ((int64_t)st->alpha_q31 * d + (1ll << 30)) >> 31;
			phbuf[i] = (uint32_t)(int64_t)((y * st->g_q24) >> 24);
		}
		const int16_t *xp = x + (size_t)done * 2;
		int16_t *dp = dst + (size_t)done * 2;
		uint32_t c4 = cnt & ~3u;
		for(uint32_t i = 0; i < c4; i += 4) {
			vsg_cexp4_t r = vsg_cexp4(vld1q_u32(phbuf + i));
			int16x4x2_t s = vld2_s16(xp + 2 * i);
			int32x4_t re = vmull_s16(s.val[0], r.i);
			re = vmlsl_s16(re, s.val[1], r.q);
			int32x4_t im = vmull_s16(s.val[0], r.q);
			im = vmlal_s16(im, s.val[1], r.i);
			int16x4x2_t o;
			o.val[0] = vqrshrn_n_s32(re, 15);
			o.val[1] = vqrshrn_n_s32(im, 15);
			vst2_s16(dp + 2 * i, o);
		}
		for(uint32_t i = c4; i < cnt; i++) {
			int16_t ri, rq;
			vsg_cexp1(phbuf[i], &ri, &rq);
			dp[2 * i] = vsg_rshr_sat16((int64_t)xp[2 * i] * ri - (int64_t)xp[2 * i + 1] * rq, 15);
			dp[2 * i + 1] = vsg_rshr_sat16((int64_t)xp[2 * i] * rq + (int64_t)xp[2 * i + 1] * ri, 15);
		}
		done += cnt;
	}
	st->pos = pos;
	st->y = y;
}
