// K-R10 resamp_farrow — cubic (Catmull-Rom) Farrow arbitrary-ratio resampler.
// Built for ppm-scale sample-rate-error impairment and file-rate -> DAC-rate matching; scalar
// (the per-output input index gather defeats NEON; at ppm ratios this path is far from the
// bottleneck — see bench). For large ratio changes resample offline (spec note).
//
// Output at fractional position i+d (d = Q32 fraction between x[i], x[i+1]), Catmull-Rom:
//   c0 = x0,  c1 = (x1 - xm1)/2,  c2 = xm1 - 2.5 x0 + 2 x1 - 0.5 x2,  c3 = (x2 - xm1)/2 + 1.5 (x0 - x1)
//   y = ((c3*d + c2)*d + c1)*d + c0, evaluated in Q15 with round-half-up at each Horner step.
// Halves are exact: coefficients are computed as 2x values and the final Horner step folds the /2.
#include <string.h>
#include <arm_neon.h>
#include "vsg_internal.h"

void vsg_farrow_init(struct vsg_farrow *st) {
	memset(st, 0, sizeof(*st));
}

static inline int16_t vsg_farrow_lane(int32_t xm1, int32_t x0, int32_t x1, int32_t x2, int32_t d_q15) {
	// 2x coefficients keep everything integral
	int32_t c3_2 = (x2 - xm1) + 3 * (x0 - x1);
	int32_t c2_2 = 2 * xm1 - 5 * x0 + 4 * x1 - x2;
	int32_t c1_2 = x1 - xm1;
	int32_t acc = (int32_t)(((int64_t)c3_2 * d_q15 + 16384) >> 15) + c2_2;
	acc = (int32_t)(((int64_t)acc * d_q15 + 16384) >> 15) + c1_2;
	acc = (int32_t)(((int64_t)acc * d_q15 + 16384) >> 15);	// == 2*(interp - x0)
	return vsg_sat16(x0 + ((acc + 1) >> 1));
}

uint32_t vsg_resamp_farrow(struct vsg_farrow *st, const int16_t *x, uint32_t n_in, int16_t *dst, uint32_t max_out, uint64_t ratio_q32) {
	// stream = hist (nhist complex) ++ x; output at stream position (phase >> 32) + frac needs
	// window [i-1 .. i+2], so i+2 <= nhist + n_in - 1
	uint32_t avail = st->nhist + n_in;
	uint32_t nout = 0;

	while(nout < max_out) {
		// 4-wide NEON burst once the whole 4-point window lives inside x[] (the scalar path
		// covers the history-straddling head and the tail). Bit-exact with the scalar chain:
		// (c*d + 2^14) >> 15 == vqrdmulh(c, d << 15) (== (2*c*(d<<15) + 2^30) >> 31, no internal
		// saturation since |d << 15| <= 2^30), and (acc + 1) >> 1 == vrshr #1.
		while(nout + 4 <= max_out) {
			uint64_t p3 = st->phase + 3 * ratio_q32;
			uint32_t i0 = (uint32_t)(st->phase >> 32);
			uint32_t i3 = (uint32_t)(p3 >> 32);
			if(i0 < st->nhist + 1 || i3 + 2 >= avail) {
				break;
			}
			const int16_t *xb = x - (size_t)st->nhist * 2;
			int32_t xm1i[4], xm1q[4], x0i[4], x0q[4], x1i[4], x1q[4], x2i[4], x2q[4], dl[4];
			uint64_t pp = st->phase;
			for(int j = 0; j < 4; j++) {
				uint32_t ii = (uint32_t)(pp >> 32);
				const int16_t *wp = xb + 2 * (size_t)(ii - 1);
				xm1i[j] = wp[0];
				xm1q[j] = wp[1];
				x0i[j] = wp[2];
				x0q[j] = wp[3];
				x1i[j] = wp[4];
				x1q[j] = wp[5];
				x2i[j] = wp[6];
				x2q[j] = wp[7];
				dl[j] = (int32_t)((pp >> 17) & 0x7FFF) << 16;
				pp += ratio_q32;
			}
			int32x4_t dv = vld1q_s32(dl);
			int16x4x2_t o;
			for(int lane = 0; lane < 2; lane++) {
				int32x4_t vm1 = vld1q_s32(lane ? xm1q : xm1i);
				int32x4_t v0 = vld1q_s32(lane ? x0q : x0i);
				int32x4_t v1 = vld1q_s32(lane ? x1q : x1i);
				int32x4_t v2 = vld1q_s32(lane ? x2q : x2i);
				int32x4_t c3 = vaddq_s32(vsubq_s32(v2, vm1), vmulq_n_s32(vsubq_s32(v0, v1), 3));
				int32x4_t c2 = vsubq_s32(vaddq_s32(vshlq_n_s32(vm1, 1), vshlq_n_s32(v1, 2)), vaddq_s32(vmulq_n_s32(v0, 5), v2));
				int32x4_t c1 = vsubq_s32(v1, vm1);
				int32x4_t acc = vaddq_s32(vqrdmulhq_s32(c3, dv), c2);
				acc = vaddq_s32(vqrdmulhq_s32(acc, dv), c1);
				acc = vqrdmulhq_s32(acc, dv);
				o.val[lane] = vqmovn_s32(vaddq_s32(v0, vrshrq_n_s32(acc, 1)));
			}
			vst2_s16(dst + 2 * nout, o);
			nout += 4;
			st->phase = p3 + ratio_q32;
		}
		if(nout >= max_out) {
			break;
		}
		uint32_t i = (uint32_t)(st->phase >> 32);
		if(i + 2 >= avail || i < 1) {
			if(i < 1) {
				// not enough pre-history yet: step forward without emitting
				if(avail < 4) {
					break;
				}
				st->phase += ratio_q32;
				continue;
			}
			break;
		}
		int32_t d_q15 = (int32_t)((st->phase >> 17) & 0x7FFF);
		const int16_t *s[4];
		for(int k = -1; k <= 2; k++) {
			uint32_t idx = i + (uint32_t)k;
			s[k + 1] = (idx < st->nhist) ? &st->hist[2 * idx] : &x[2 * (idx - st->nhist)];
		}
		dst[2 * nout] = vsg_farrow_lane(s[0][0], s[1][0], s[2][0], s[3][0], d_q15);
		dst[2 * nout + 1] = vsg_farrow_lane(s[0][1], s[1][1], s[2][1], s[3][1], d_q15);
		nout++;
		st->phase += ratio_q32;
	}

	// keep the last 4 stream samples as history, rebase phase onto them
	uint32_t keep = (avail < 4) ? avail : 4;
	int16_t nh[8];
	for(uint32_t k = 0; k < keep; k++) {
		uint32_t idx = avail - keep + k;
		const int16_t *sp = (idx < st->nhist) ? &st->hist[2 * idx] : &x[2 * (idx - st->nhist)];
		nh[2 * k] = sp[0];
		nh[2 * k + 1] = sp[1];
	}
	memcpy(st->hist, nh, (size_t)keep * 4);
	uint64_t consumed = (uint64_t)(avail - keep) << 32;
	st->phase = (st->phase > consumed) ? st->phase - consumed : 0;
	st->nhist = keep;
	return nout;
}
