// Internal declarations shared between kernel translation units (and tests/ref.c, which reuses the
// helpers so the reference model pins the same bit-level semantics).
#ifndef VSG_INTERNAL_H
#define VSG_INTERNAL_H

#include <arm_neon.h>
#include "vsg.h"

// Shared complex-exponential LUT: 1024 entries of {I, Q, dI, dQ} int16 (8 KB), full wave, amplitude
// 32767, deltas to the next (wrapped) entry so lookup never touches entry idx+1. Lookup:
//   idx = phase >> 22, frac = (phase >> 7) & 0x7FFF
//   out = val + ((delta * frac + 2^14) >> 15)
// Linear-interp error for a 1024-point sine is ~5e-6 of full scale -> spurs < -100 dBc, comfortably
// past the spec's -90 dBc target. (The spec suggests a quarter-wave table; a full-wave table with
// stored deltas costs 8 KB instead of 2 KB but removes all quadrant logic from the NEON gather path.)
extern int16_t vsg_cexp_lut[4096];

void vsg_cexp_lut_build(void);

// Internal double-precision radix-2 FFT for config-time builders (interleaved re/im, in-place).
void vsg_dfft(double *x, uint32_t n, int inverse);

// K-R7 internals shared with the reference model.
int vsg_fft_stage_shift(int16_t maxv, int radix4);
int16_t vsg_fft_scan_max(const int16_t *x, uint32_t n2);

// K-R6 per-output rows (sub-4 tail; mirrored by the reference model).
void vsg_fircc_rows(const struct vsg_fircc *f, uint32_t m0, uint32_t m1, int16_t *dst);

static inline int16_t vsg_sat16(int32_t v) {
	if(v > 32767) {
		return 32767;
	}
	if(v < -32768) {
		return -32768;
	}
	return (int16_t)v;
}

// Round-half-up shift then saturate; bit-exact with NEON SQRSHRN/SQRSHL (rounding constant added in
// full precision, hence the int64 argument).
static inline int16_t vsg_rshr_sat16(int64_t acc, unsigned sh) {
	int64_t v = (acc + ((int64_t)1 << (sh - 1))) >> sh;
	if(v > 32767) {
		return 32767;
	}
	if(v < -32768) {
		return -32768;
	}
	return (int16_t)v;
}

// sat16((a*b + 2^14) >> 15) — bit-exact with NEON SQRDMULH (including the -32768*-32768 case).
static inline int16_t vsg_q15mul(int16_t a, int16_t b) {
	return vsg_rshr_sat16((int64_t)a * b, 15);
}

static inline void vsg_cexp1(uint32_t phase, int16_t *oi, int16_t *oq) {
	uint32_t idx = phase >> 22;
	int32_t frac = (int32_t)((phase >> 7) & 0x7FFF);
	const int16_t *e = &vsg_cexp_lut[idx * 4];
	*oi = (int16_t)(e[0] + (((int32_t)e[2] * frac + 16384) >> 15));
	*oq = (int16_t)(e[1] + (((int32_t)e[3] * frac + 16384) >> 15));
}

// Closed-form K-R1 state advance over n samples (uint32 wrap-exact): phase += n*dphase + n(n-1)/2 * dd.
static inline void vsg_nco_advance(struct vsg_nco *st, uint32_t n, uint32_t dd) {
	uint32_t tri = (uint32_t)(((uint64_t)n * (n - 1)) / 2);
	st->phase += n * st->dphase + tri * dd;
	st->dphase += n * dd;
}

// Vector cexp core: 4 phases -> 4 complex LUT+lerp results (I and Q as separate int16x4).
typedef struct {
	int16x4_t i;
	int16x4_t q;
} vsg_cexp4_t;

static inline vsg_cexp4_t vsg_cexp4(uint32x4_t p) {
	uint32x4_t idx = vshrq_n_u32(p, 22);
	uint32x4_t frw = vandq_u32(vshrq_n_u32(p, 7), vdupq_n_u32(0x7FFF));
	int16x4_t frac = vreinterpret_s16_u16(vmovn_u32(frw));

	const int16_t *l = vsg_cexp_lut;
	int16x4x4_t g;
	g.val[0] = vdup_n_s16(0);
	g.val[1] = vdup_n_s16(0);
	g.val[2] = vdup_n_s16(0);
	g.val[3] = vdup_n_s16(0);
	g = vld4_lane_s16(l + 4 * vgetq_lane_u32(idx, 0), g, 0);
	g = vld4_lane_s16(l + 4 * vgetq_lane_u32(idx, 1), g, 1);
	g = vld4_lane_s16(l + 4 * vgetq_lane_u32(idx, 2), g, 2);
	g = vld4_lane_s16(l + 4 * vgetq_lane_u32(idx, 3), g, 3);

	int32x4_t li = vrshrq_n_s32(vmull_s16(g.val[2], frac), 15);
	int32x4_t lq = vrshrq_n_s32(vmull_s16(g.val[3], frac), 15);
	vsg_cexp4_t r;
	r.i = vqmovn_s32(vaddw_s16(li, g.val[0]));
	r.q = vqmovn_s32(vaddw_s16(lq, g.val[1]));
	return r;
}

// Q-lane delay by L/2 output samples for oq_stagger, applied in place over n complex outputs.
void vsg_firinterp_oq_apply(struct vsg_firinterp *f, int16_t *dst, uint32_t n);

// K-R5 per-output inner loops over the assembled work buffer, rows [m0, m1). Used for the sub-4
// row tail of the grouped NEON kernels and by the reference model.
static inline void vsg_firinterp_cc_rows(const struct vsg_firinterp *f, uint32_t m0, uint32_t m1, int16_t *dst) {
	uint32_t tp = f->ntaps_pp;
	for(uint32_t m = m0; m < m1; m++) {
		const int16_t *xw = f->work + m * 2;
		int16_t *dp = dst + m * f->L * 2;
		for(uint32_t p = 0; p < f->L; p++) {
			const int16_t *t = f->taps + p * tp * 2;
			int32_t ai = 0;
			int32_t aq = 0;
			for(uint32_t k = 0; k < tp; k++) {
				ai += (int32_t)t[2 * k] * xw[2 * k];
				aq += (int32_t)t[2 * k + 1] * xw[2 * k + 1];
			}
			dp[2 * p] = vsg_rshr_sat16(ai, f->shift);
			dp[2 * p + 1] = vsg_rshr_sat16(aq, f->shift);
		}
	}
}

static inline void vsg_firinterp_rr_rows(const struct vsg_firinterp *f, uint32_t m0, uint32_t m1, int16_t *dst) {
	uint32_t tp = f->ntaps_pp;
	for(uint32_t m = m0; m < m1; m++) {
		const int16_t *xw = f->work + m;
		int16_t *dp = dst + m * f->L;
		for(uint32_t p = 0; p < f->L; p++) {
			const int16_t *t = f->taps_r + p * tp;
			int32_t a = 0;
			for(uint32_t k = 0; k < tp; k++) {
				a += (int32_t)t[k] * xw[k];
			}
			dp[p] = vsg_rshr_sat16(a, f->shift);
		}
	}
}

#endif
