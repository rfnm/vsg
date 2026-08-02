// K-R6 fir_cc — complex-taps FIR (channel filter / multipath impairment), streaming, NEON.
// Same grouped structure as K-R5: 4 consecutive outputs share the input-window loads, tap re/im
// broadcast; 4 accumulator chains. y[n] = sum_k t[k] * x[n-k] with complex t.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

int vsg_fircc_init(struct vsg_fircc *f, const float *taps_iq, uint32_t ntaps, uint32_t max_n) {
	if(ntaps < 1 || ntaps > 128 || max_n == 0) {
		return -1;
	}
	memset(f, 0, sizeof(*f));
	uint32_t tp = (ntaps + 3) & ~3u;
	f->ntaps = tp;
	f->max_n = max_n;

	double maxc = 0.0;
	for(uint32_t k = 0; k < 2 * ntaps; k++) {
		if(fabs((double)taps_iq[k]) > maxc) {
			maxc = fabs((double)taps_iq[k]);
		}
	}
	if(maxc <= 0.0) {
		return -1;
	}
	// guard: sum(|re_q| + |im_q|) <= 65535 makes the int32 accumulators overflow-free
	int sh;
	for(sh = 20; sh > 4; sh--) {
		if(lrint(maxc * (double)(1 << sh)) > 32767) {
			continue;
		}
		long ssum = 0;
		for(uint32_t k = 0; k < ntaps; k++) {
			ssum += labs(lrint((double)taps_iq[2 * k] * (double)(1 << sh)));
			ssum += labs(lrint((double)taps_iq[2 * k + 1] * (double)(1 << sh)));
		}
		if(ssum <= 65535) {
			break;
		}
	}
	if(sh <= 4) {
		return -1;
	}
	f->shift = sh;

	f->tr = aligned_alloc(16, (size_t)tp * sizeof(int16_t));
	f->ti = aligned_alloc(16, (size_t)tp * sizeof(int16_t));
	f->hist = calloc((size_t)(tp - 1) * 2, sizeof(int16_t));
	f->work = aligned_alloc(16, (size_t)(tp - 1 + max_n) * 2 * sizeof(int16_t));
	if(!f->tr || !f->ti || !f->hist || !f->work) {
		vsg_fircc_free(f);
		return -1;
	}
	// reversed, zero padding at the low (oldest-reach) end: tr[k] = t[tp-1-k] for tp-1-k < ntaps
	for(uint32_t k = 0; k < tp; k++) {
		uint32_t j = tp - 1 - k;
		f->tr[k] = (j < ntaps) ? (int16_t)lrint((double)taps_iq[2 * j] * (double)(1 << sh)) : 0;
		f->ti[k] = (j < ntaps) ? (int16_t)lrint((double)taps_iq[2 * j + 1] * (double)(1 << sh)) : 0;
	}
	return 0;
}

void vsg_fircc_reset(struct vsg_fircc *f) {
	memset(f->hist, 0, (size_t)(f->ntaps - 1) * 2 * sizeof(int16_t));
}

void vsg_fircc_free(struct vsg_fircc *f) {
	free(f->tr);
	free(f->ti);
	free(f->hist);
	free(f->work);
	memset(f, 0, sizeof(*f));
}

// per-output rows, shared by the sub-4 tail (and mirrored in tests/ref.c)
void vsg_fircc_rows(const struct vsg_fircc *f, uint32_t m0, uint32_t m1, int16_t *dst) {
	uint32_t tp = f->ntaps;
	for(uint32_t m = m0; m < m1; m++) {
		const int16_t *xw = f->work + m * 2;
		int32_t ar = 0;
		int32_t ai = 0;
		for(uint32_t k = 0; k < tp; k++) {
			ar += (int32_t)f->tr[k] * xw[2 * k] - (int32_t)f->ti[k] * xw[2 * k + 1];
			ai += (int32_t)f->tr[k] * xw[2 * k + 1] + (int32_t)f->ti[k] * xw[2 * k];
		}
		dst[2 * m] = vsg_rshr_sat16(ar, f->shift);
		dst[2 * m + 1] = vsg_rshr_sat16(ai, f->shift);
	}
}

void vsg_fircc_run(struct vsg_fircc *f, const int16_t *x, uint32_t n, int16_t *dst) {
	uint32_t tp = f->ntaps;
	uint32_t hn = tp - 1;
	int16_t *w = f->work;
	int32x4_t vsh = vdupq_n_s32(-f->shift);

	memcpy(w, f->hist, hn * 4);
	memcpy(w + hn * 2, x, (size_t)n * 4);

	// 8 outputs per iteration on 4 independent accumulator chains: the in-order A53 stalls on
	// back-to-back vmlal into the same register, so pairing two 4-output groups doubles the ILP
	// (same trick as the K-R5 grouped path). int32 accumulation is overflow-guarded by the tap
	// quantizer, so any grouping is exactly associative — bit-identical to the 4-wide path.
	uint32_t m8 = n & ~7u;
	for(uint32_t m = 0; m < m8; m += 8) {
		const int16_t *xw0 = w + m * 2;
		const int16_t *xw1 = w + m * 2 + 8;
		int32x4_t ar0 = vdupq_n_s32(0);
		int32x4_t ai0 = vdupq_n_s32(0);
		int32x4_t ar1 = vdupq_n_s32(0);
		int32x4_t ai1 = vdupq_n_s32(0);
		for(uint32_t k = 0; k < tp; k++) {
			int16x4_t trd = vld1_dup_s16(f->tr + k);
			int16x4_t tid = vld1_dup_s16(f->ti + k);
			int16x4x2_t xv0 = vld2_s16(xw0 + 2 * k);
			int16x4x2_t xv1 = vld2_s16(xw1 + 2 * k);
			ar0 = vmlal_s16(ar0, xv0.val[0], trd);
			ar1 = vmlal_s16(ar1, xv1.val[0], trd);
			ai0 = vmlal_s16(ai0, xv0.val[1], trd);
			ai1 = vmlal_s16(ai1, xv1.val[1], trd);
			ar0 = vmlsl_s16(ar0, xv0.val[1], tid);
			ar1 = vmlsl_s16(ar1, xv1.val[1], tid);
			ai0 = vmlal_s16(ai0, xv0.val[0], tid);
			ai1 = vmlal_s16(ai1, xv1.val[0], tid);
		}
		int16x4x2_t o0;
		o0.val[0] = vqmovn_s32(vqrshlq_s32(ar0, vsh));
		o0.val[1] = vqmovn_s32(vqrshlq_s32(ai0, vsh));
		vst2_s16(dst + 2 * m, o0);
		int16x4x2_t o1;
		o1.val[0] = vqmovn_s32(vqrshlq_s32(ar1, vsh));
		o1.val[1] = vqmovn_s32(vqrshlq_s32(ai1, vsh));
		vst2_s16(dst + 2 * m + 8, o1);
	}
	vsg_fircc_rows(f, m8, n, dst);

	memcpy(f->hist, w + n * 2, hn * 4);
}

// K-C1 companion: exponential-decay Rayleigh multipath taps, unit total power, tap 0 scaled to be
// the strongest so the response stays roughly flat-causal.
void vsg_multipath_gen(float *taps_iq, uint32_t ntaps, double decay_per_tap_db, uint32_t seed) {
	struct vsg_rng rng;
	vsg_rng_seed(&rng, seed);
	double p = 0.0;
	for(uint32_t k = 0; k < ntaps; k++) {
		double u1 = ((double)vsg_rng_u32(&rng) + 1.0) / 4294967296.0;
		double u2 = (double)vsg_rng_u32(&rng) / 4294967296.0;
		double m = sqrt(-2.0 * log(u1)) * pow(10.0, -decay_per_tap_db * (double)k / 20.0);
		if(k == 0) {
			m = 1.0;	// LOS reference
		}
		taps_iq[2 * k] = (float)(m * cos(2.0 * M_PI * u2));
		taps_iq[2 * k + 1] = (float)(m * sin(2.0 * M_PI * u2));
		p += (double)taps_iq[2 * k] * taps_iq[2 * k] + (double)taps_iq[2 * k + 1] * taps_iq[2 * k + 1];
	}
	double g = 1.0 / sqrt(p);
	for(uint32_t k = 0; k < 2 * ntaps; k++) {
		taps_iq[k] = (float)(taps_iq[k] * g);
	}
}
