// Sample-domain kernels, NEON (aarch64-only — the library's sole target). Each kernel handles its
// sub-vector remainder with a per-sample tail that replicates the NEON rounding exactly, so results
// are independent of block size. tests/ref.c holds an independent per-sample model of every kernel
// and the suite enforces bit-equality.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include <string.h>
#include <math.h>
#include "vsg_internal.h"

// ------------------------------------------------------------------ K-R1 nco_gen

static void vsg_nco_tail(struct vsg_nco *st, const int16_t *src, int16_t *dst, uint32_t n, uint32_t dd, int16_t gain_q15) {
	uint32_t phase = st->phase;
	uint32_t dphase = st->dphase;
	for(uint32_t i = 0; i < n; i++) {
		int16_t ri, rq;
		vsg_cexp1(phase, &ri, &rq);
		ri = vsg_q15mul(ri, gain_q15);
		rq = vsg_q15mul(rq, gain_q15);
		if(src) {
			int32_t si = src[2 * i];
			int32_t sq = src[2 * i + 1];
			dst[2 * i] = vsg_rshr_sat16((int64_t)si * ri - (int64_t)sq * rq, 15);
			dst[2 * i + 1] = vsg_rshr_sat16((int64_t)si * rq + (int64_t)sq * ri, 15);
		} else {
			dst[2 * i] = ri;
			dst[2 * i + 1] = rq;
		}
		phase += dphase;
		dphase += dd;
	}
	st->phase = phase;
	st->dphase = dphase;
}

void vsg_nco_gen(struct vsg_nco *st, const int16_t *src, int16_t *dst, uint32_t n, int32_t ddphase, int16_t gain_q15) {
	uint32_t n4 = n & ~3u;
	uint32_t dd = (uint32_t)ddphase;
	if(n4 == 0) {
		vsg_nco_tail(st, src, dst, n, dd, gain_q15);
		return;
	}
	uint32_t phase = st->phase;
	uint32_t dphase = st->dphase;
	int16x4_t gain = vdup_n_s16(gain_q15);

	// lane i holds phase + i*dphase + tri(i)*dd, tri = {0,0,1,3}; per 4 samples:
	// P += (DP << 2) + 6*dd, DP += 4*dd (exact mod-2^32 chirp recurrence)
	uint32_t pinit[4] = { phase, phase + dphase, phase + 2 * dphase + dd, phase + 3 * dphase + 3 * dd };
	uint32_t dinit[4] = { dphase, dphase + dd, dphase + 2 * dd, dphase + 3 * dd };
	uint32x4_t p = vld1q_u32(pinit);
	uint32x4_t dp = vld1q_u32(dinit);
	uint32x4_t dd6 = vdupq_n_u32(6 * dd);
	uint32x4_t dd4 = vdupq_n_u32(4 * dd);
	uint32x4_t step = vdupq_n_u32(4 * dphase);

	if(src == NULL) {
		for(uint32_t i = 0; i < n4; i += 4) {
			vsg_cexp4_t r = vsg_cexp4(p);
			int16x4x2_t o;
			o.val[0] = vqrdmulh_s16(r.i, gain);
			o.val[1] = vqrdmulh_s16(r.q, gain);
			vst2_s16(dst + 2 * i, o);
			if(dd) {
				p = vaddq_u32(p, vaddq_u32(vshlq_n_u32(dp, 2), dd6));
				dp = vaddq_u32(dp, dd4);
			} else {
				p = vaddq_u32(p, step);
			}
		}
	} else {
		for(uint32_t i = 0; i < n4; i += 4) {
			vsg_cexp4_t r = vsg_cexp4(p);
			int16x4_t ri = vqrdmulh_s16(r.i, gain);
			int16x4_t rq = vqrdmulh_s16(r.q, gain);
			int16x4x2_t s = vld2_s16(src + 2 * i);
			int32x4_t re = vmull_s16(s.val[0], ri);
			re = vmlsl_s16(re, s.val[1], rq);
			int32x4_t im = vmull_s16(s.val[0], rq);
			im = vmlal_s16(im, s.val[1], ri);
			int16x4x2_t o;
			o.val[0] = vqrshrn_n_s32(re, 15);
			o.val[1] = vqrshrn_n_s32(im, 15);
			vst2_s16(dst + 2 * i, o);
			if(dd) {
				p = vaddq_u32(p, vaddq_u32(vshlq_n_u32(dp, 2), dd6));
				dp = vaddq_u32(dp, dd4);
			} else {
				p = vaddq_u32(p, step);
			}
		}
	}
	vsg_nco_advance(st, n4, dd);
	if(n != n4) {
		vsg_nco_tail(st, src ? src + 2 * n4 : NULL, dst + 2 * n4, n - n4, dd, gain_q15);
	}
}

void vsg_cexp_block(const uint32_t *phase, int16_t *dst, uint32_t n, int16_t gain_q15) {
	uint32_t n4 = n & ~3u;
	int16x4_t gain = vdup_n_s16(gain_q15);
	for(uint32_t i = 0; i < n4; i += 4) {
		vsg_cexp4_t r = vsg_cexp4(vld1q_u32(phase + i));
		int16x4x2_t o;
		o.val[0] = vqrdmulh_s16(r.i, gain);
		o.val[1] = vqrdmulh_s16(r.q, gain);
		vst2_s16(dst + 2 * i, o);
	}
	for(uint32_t i = n4; i < n; i++) {
		int16_t ri, rq;
		vsg_cexp1(phase[i], &ri, &rq);
		dst[2 * i] = vsg_q15mul(ri, gain_q15);
		dst[2 * i + 1] = vsg_q15mul(rq, gain_q15);
	}
}

// ------------------------------------------------------------------ K-R2 shape_osc

void vsg_shape_osc(struct vsg_osc *st, const int16_t *lut, int16_t *dst, uint32_t n) {
	uint32_t n4 = n & ~3u;
	uint32_t pinit[4] = { st->phase, st->phase + st->dphase, st->phase + 2 * st->dphase, st->phase + 3 * st->dphase };
	uint32x4_t p = vld1q_u32(pinit);
	uint32x4_t step = vdupq_n_u32(4 * st->dphase);

	for(uint32_t i = 0; i < n4; i += 4) {
		uint32x4_t idx = vshrq_n_u32(p, 22);
		uint32x4_t frw = vandq_u32(vshrq_n_u32(p, 7), vdupq_n_u32(0x7FFF));
		int16x4_t frac = vreinterpret_s16_u16(vmovn_u32(frw));
		int16x4x2_t g;
		g.val[0] = vdup_n_s16(0);
		g.val[1] = vdup_n_s16(0);
		g = vld2_lane_s16(lut + 2 * vgetq_lane_u32(idx, 0), g, 0);
		g = vld2_lane_s16(lut + 2 * vgetq_lane_u32(idx, 1), g, 1);
		g = vld2_lane_s16(lut + 2 * vgetq_lane_u32(idx, 2), g, 2);
		g = vld2_lane_s16(lut + 2 * vgetq_lane_u32(idx, 3), g, 3);
		int32x4_t lv = vrshrq_n_s32(vmull_s16(g.val[1], frac), 15);
		vst1_s16(dst + i, vqmovn_s32(vaddw_s16(lv, g.val[0])));
		p = vaddq_u32(p, step);
	}
	st->phase += n4 * st->dphase;
	for(uint32_t i = n4; i < n; i++) {
		uint32_t idx = st->phase >> 22;
		int32_t frac = (int32_t)((st->phase >> 7) & 0x7FFF);
		dst[i] = (int16_t)(lut[2 * idx] + (((int32_t)lut[2 * idx + 1] * frac + 16384) >> 15));
		st->phase += st->dphase;
	}
}

// ------------------------------------------------------------------ K-R3 env_mul / env_am

void vsg_env_mul(const int16_t *x, const int16_t *env_q14, int16_t *dst, uint32_t n) {
	uint32_t n4 = n & ~3u;
	for(uint32_t i = 0; i < n4; i += 4) {
		int16x4x2_t s = vld2_s16(x + 2 * i);
		int16x4_t e = vld1_s16(env_q14 + i);
		int16x4x2_t o;
		o.val[0] = vqrshrn_n_s32(vmull_s16(s.val[0], e), 14);
		o.val[1] = vqrshrn_n_s32(vmull_s16(s.val[1], e), 14);
		vst2_s16(dst + 2 * i, o);
	}
	for(uint32_t i = n4; i < n; i++) {
		dst[2 * i] = vsg_rshr_sat16((int64_t)x[2 * i] * env_q14[i], 14);
		dst[2 * i + 1] = vsg_rshr_sat16((int64_t)x[2 * i + 1] * env_q14[i], 14);
	}
}

void vsg_env_am(const int16_t *x, const int16_t *shape_q15, int16_t offset_q14, int16_t depth_q14, int16_t *dst, uint32_t n) {
	uint32_t n4 = n & ~3u;
	int16x4_t off = vdup_n_s16(offset_q14);
	int16x4_t dep = vdup_n_s16(depth_q14);
	for(uint32_t i = 0; i < n4; i += 4) {
		int16x4_t e = vqadd_s16(off, vqrdmulh_s16(dep, vld1_s16(shape_q15 + i)));
		int16x4x2_t s = vld2_s16(x + 2 * i);
		int16x4x2_t o;
		o.val[0] = vqrshrn_n_s32(vmull_s16(s.val[0], e), 14);
		o.val[1] = vqrshrn_n_s32(vmull_s16(s.val[1], e), 14);
		vst2_s16(dst + 2 * i, o);
	}
	for(uint32_t i = n4; i < n; i++) {
		int32_t e = vsg_sat16((int32_t)offset_q14 + vsg_q15mul(depth_q14, shape_q15[i]));
		dst[2 * i] = vsg_rshr_sat16((int64_t)x[2 * i] * e, 14);
		dst[2 * i + 1] = vsg_rshr_sat16((int64_t)x[2 * i + 1] * e, 14);
	}
}

// ------------------------------------------------------------------ K-R4 pm_exp

// Phase integration is a strict prefix dependency; steps + prefix run scalar (one widening
// multiply-accumulate per sample), the LUT/gain back-end runs on the vector cexp core in chunks.
#define VSG_PM_CHUNK 256

void vsg_pm_exp(struct vsg_pm *st, const int16_t *freq_q15, int16_t *dst, uint32_t n, uint32_t k_dev, int16_t gain_q15) {
	uint32_t phbuf[VSG_PM_CHUNK];
	uint32_t phase = st->phase;
	uint32_t done = 0;
	while(done < n) {
		uint32_t cnt = n - done;
		if(cnt > VSG_PM_CHUNK) {
			cnt = VSG_PM_CHUNK;
		}
		for(uint32_t i = 0; i < cnt; i++) {
			int32_t step = (int32_t)(((int64_t)freq_q15[done + i] * (int64_t)k_dev) >> 15);
			phase += (uint32_t)step;
			phbuf[i] = phase;
		}
		vsg_cexp_block(phbuf, dst + 2 * done, cnt, gain_q15);
		done += cnt;
	}
	st->phase = phase;
}

// ------------------------------------------------------------------ K-R5 firinterp

void vsg_firinterp_oq_apply(struct vsg_firinterp *f, int16_t *dst, uint32_t n) {
	uint32_t d = f->L / 2;
	uint32_t pos = f->oq_pos;
	for(uint32_t i = 0; i < n; i++) {
		int16_t q = dst[2 * i + 1];
		dst[2 * i + 1] = f->oq_dline[pos];
		f->oq_dline[pos] = q;
		pos++;
		if(pos == d) {
			pos = 0;
		}
	}
	f->oq_pos = pos;
}

// Four consecutive outputs (input positions m..m+3) for np banks at once: the int16x8 window load
// covers the 4 output positions' element k for both I and Q lanes and is shared across banks; the
// tap is a real scalar broadcast. Per-lane int32 accumulation runs over k in scalar order, so the
// result is bit-identical to vsg_firinterp_cc_rows. np must be a compile-time constant (<= 4) at
// each call site so the acc array stays in registers.
static inline __attribute__((always_inline)) void vsg_fi_cc_m4(const struct vsg_firinterp *f, uint32_t m, uint32_t p0, uint32_t np, int32x4_t vsh, int16_t *dst) {
	const int16_t *xw = f->work + m * 2;
	uint32_t tp = f->ntaps_pp;
	uint32_t stride = f->L * 2;
	int32x4_t acc[4][2];

	for(uint32_t j = 0; j < np; j++) {
		acc[j][0] = vdupq_n_s32(0);
		acc[j][1] = vdupq_n_s32(0);
	}
	for(uint32_t k = 0; k < tp; k++) {
		int16x8_t x8 = vld1q_s16(xw + 2 * k);
		int16x4_t xl = vget_low_s16(x8);
		int16x4_t xh = vget_high_s16(x8);
		for(uint32_t j = 0; j < np; j++) {
			int16x4_t d = vld1_dup_s16(f->taps_r + (p0 + j) * tp + k);
			acc[j][0] = vmlal_s16(acc[j][0], xl, d);
			acc[j][1] = vmlal_s16(acc[j][1], xh, d);
		}
	}
	for(uint32_t j = 0; j < np; j++) {
		int32x2_t s0 = vreinterpret_s32_s16(vqmovn_s32(vqrshlq_s32(acc[j][0], vsh)));	// I0 Q0 | I1 Q1
		int32x2_t s1 = vreinterpret_s32_s16(vqmovn_s32(vqrshlq_s32(acc[j][1], vsh)));	// I2 Q2 | I3 Q3
		int16_t *dp = dst + (m * f->L + p0 + j) * 2;
		vst1_lane_s32((int32_t *)(dp), s0, 0);
		vst1_lane_s32((int32_t *)(dp + stride), s0, 1);
		vst1_lane_s32((int32_t *)(dp + 2 * stride), s1, 0);
		vst1_lane_s32((int32_t *)(dp + 3 * stride), s1, 1);
	}
}

// Eight consecutive outputs for up to 2 banks: at L <= 2 the 4-position group only has 2-4
// accumulator chains, not enough to hide vmlal latency; 8 positions x 2 banks restores 8 chains.
static inline __attribute__((always_inline)) void vsg_fi_cc_m8(const struct vsg_firinterp *f, uint32_t m, uint32_t np, int32x4_t vsh, int16_t *dst) {
	const int16_t *xw = f->work + m * 2;
	uint32_t tp = f->ntaps_pp;
	uint32_t stride = f->L * 2;
	int32x4_t acc[2][4];

	for(uint32_t j = 0; j < np; j++) {
		for(uint32_t h = 0; h < 4; h++) {
			acc[j][h] = vdupq_n_s32(0);
		}
	}
	for(uint32_t k = 0; k < tp; k++) {
		int16x8_t xa = vld1q_s16(xw + 2 * k);
		int16x8_t xb = vld1q_s16(xw + 2 * k + 8);
		for(uint32_t j = 0; j < np; j++) {
			int16x4_t d = vld1_dup_s16(f->taps_r + j * tp + k);
			acc[j][0] = vmlal_s16(acc[j][0], vget_low_s16(xa), d);
			acc[j][1] = vmlal_s16(acc[j][1], vget_high_s16(xa), d);
			acc[j][2] = vmlal_s16(acc[j][2], vget_low_s16(xb), d);
			acc[j][3] = vmlal_s16(acc[j][3], vget_high_s16(xb), d);
		}
	}
	for(uint32_t j = 0; j < np; j++) {
		int16_t *dp = dst + (m * f->L + j) * 2;
		for(uint32_t h = 0; h < 4; h++) {
			int32x2_t s = vreinterpret_s32_s16(vqmovn_s32(vqrshlq_s32(acc[j][h], vsh)));
			vst1_lane_s32((int32_t *)(dp + 2 * h * stride), s, 0);
			vst1_lane_s32((int32_t *)(dp + (2 * h + 1) * stride), s, 1);
		}
	}
}

static inline __attribute__((always_inline)) void vsg_fi_rr_m4(const struct vsg_firinterp *f, uint32_t m, uint32_t p0, uint32_t np, int32x4_t vsh, int16_t *dst) {
	const int16_t *xw = f->work + m;
	uint32_t tp = f->ntaps_pp;
	int32x4_t acc[4];

	for(uint32_t j = 0; j < np; j++) {
		acc[j] = vdupq_n_s32(0);
	}
	for(uint32_t k = 0; k < tp; k++) {
		int16x4_t x4 = vld1_s16(xw + k);
		for(uint32_t j = 0; j < np; j++) {
			int16x4_t d = vld1_dup_s16(f->taps_r + (p0 + j) * tp + k);
			acc[j] = vmlal_s16(acc[j], x4, d);
		}
	}
	for(uint32_t j = 0; j < np; j++) {
		int16x4_t r = vqmovn_s32(vqrshlq_s32(acc[j], vsh));	// outputs m..m+3 of bank p0+j
		int16_t *dp = dst + m * f->L + p0 + j;
		vst1_lane_s16(dp, r, 0);
		vst1_lane_s16(dp + f->L, r, 1);
		vst1_lane_s16(dp + 2 * f->L, r, 2);
		vst1_lane_s16(dp + 3 * f->L, r, 3);
	}
}

void vsg_firinterp_cc(struct vsg_firinterp *f, const int16_t *syms, uint32_t nsym, int16_t *dst) {
	uint32_t hn = f->ntaps_pp - 1;
	int16_t *w = f->work;
	int32x4_t vsh = vdupq_n_s32(-f->shift);

	memcpy(w, f->hist, hn * 4);
	memcpy(w + hn * 2, syms, (size_t)nsym * 4);

	uint32_t m = 0;
	if(f->L == 2) {
		for(; m + 8 <= nsym; m += 8) {
			vsg_fi_cc_m8(f, m, 2, vsh, dst);
		}
	} else if(f->L == 1) {
		for(; m + 8 <= nsym; m += 8) {
			vsg_fi_cc_m8(f, m, 1, vsh, dst);
		}
	}
	for(; m + 4 <= nsym; m += 4) {
		for(uint32_t p = 0; p < f->L; ) {
			uint32_t np = f->L - p;
			switch(np < 4 ? np : 4) {
			case 4:
				vsg_fi_cc_m4(f, m, p, 4, vsh, dst);
				p += 4;
				break;
			case 3:
				vsg_fi_cc_m4(f, m, p, 3, vsh, dst);
				p += 3;
				break;
			case 2:
				vsg_fi_cc_m4(f, m, p, 2, vsh, dst);
				p += 2;
				break;
			default:
				vsg_fi_cc_m4(f, m, p, 1, vsh, dst);
				p += 1;
				break;
			}
		}
	}
	vsg_firinterp_cc_rows(f, m, nsym, dst);

	memcpy(f->hist, w + nsym * 2, hn * 4);
	if(f->oq_stagger) {
		vsg_firinterp_oq_apply(f, dst, nsym * f->L);
	}
}

void vsg_firinterp_rr(struct vsg_firinterp *f, const int16_t *in, uint32_t n, int16_t *dst) {
	uint32_t hn = f->ntaps_pp - 1;
	int16_t *w = f->work;
	int32x4_t vsh = vdupq_n_s32(-f->shift);

	memcpy(w, f->hist, hn * 2);
	memcpy(w + hn, in, (size_t)n * 2);

	uint32_t m4 = n & ~3u;
	for(uint32_t m = 0; m < m4; m += 4) {
		for(uint32_t p = 0; p < f->L; ) {
			uint32_t np = f->L - p;
			switch(np < 4 ? np : 4) {
			case 4:
				vsg_fi_rr_m4(f, m, p, 4, vsh, dst);
				p += 4;
				break;
			case 3:
				vsg_fi_rr_m4(f, m, p, 3, vsh, dst);
				p += 3;
				break;
			case 2:
				vsg_fi_rr_m4(f, m, p, 2, vsh, dst);
				p += 2;
				break;
			default:
				vsg_fi_rr_m4(f, m, p, 1, vsh, dst);
				p += 1;
				break;
			}
		}
	}
	vsg_firinterp_rr_rows(f, m4, n, dst);

	memcpy(f->hist, w + n, hn * 2);
}

// ------------------------------------------------------------------ K-R11 vector utilities

void vsg_vscale(const int16_t *x, int16_t *dst, uint32_t n_elems, int16_t gain_q15) {
	uint32_t n8 = n_elems & ~7u;
	int16x8_t g = vdupq_n_s16(gain_q15);
	for(uint32_t i = 0; i < n8; i += 8) {
		vst1q_s16(dst + i, vqrdmulhq_s16(vld1q_s16(x + i), g));
	}
	for(uint32_t i = n8; i < n_elems; i++) {
		dst[i] = vsg_q15mul(x[i], gain_q15);
	}
}

void vsg_vconj(const int16_t *x, int16_t *dst, uint32_t n) {
	uint32_t n8 = n & ~7u;
	for(uint32_t i = 0; i < n8; i += 8) {
		int16x8x2_t s = vld2q_s16(x + 2 * i);
		s.val[1] = vqnegq_s16(s.val[1]);
		vst2q_s16(dst + 2 * i, s);
	}
	for(uint32_t i = n8; i < n; i++) {
		dst[2 * i] = x[2 * i];
		int16_t q = x[2 * i + 1];
		dst[2 * i + 1] = (q == -32768) ? 32767 : (int16_t)(-q);
	}
}

void vsg_vadd(const int16_t *a, const int16_t *b, int16_t *dst, uint32_t n_elems) {
	uint32_t n8 = n_elems & ~7u;
	for(uint32_t i = 0; i < n8; i += 8) {
		vst1q_s16(dst + i, vqaddq_s16(vld1q_s16(a + i), vld1q_s16(b + i)));
	}
	for(uint32_t i = n8; i < n_elems; i++) {
		dst[i] = vsg_sat16((int32_t)a[i] + b[i]);
	}
}

int16_t vsg_vmax_abs(const int16_t *x, uint32_t n_elems) {
	uint32_t n8 = n_elems & ~7u;
	int16x8_t m = vdupq_n_s16(0);
	for(uint32_t i = 0; i < n8; i += 8) {
		m = vmaxq_s16(m, vqabsq_s16(vld1q_s16(x + i)));
	}
	int16_t r = vmaxvq_s16(m);
	for(uint32_t i = n8; i < n_elems; i++) {
		int16_t a = (x[i] == -32768) ? 32767 : (int16_t)((x[i] < 0) ? -x[i] : x[i]);
		if(a > r) {
			r = a;
		}
	}
	return r;
}

uint64_t vsg_vpow_sum(const int16_t *x, uint32_t n) {
	uint32_t n4 = n & ~3u;
	int64x2_t acc0 = vdupq_n_s64(0);
	int64x2_t acc1 = vdupq_n_s64(0);
	for(uint32_t i = 0; i < n4; i += 4) {
		int16x8_t v = vld1q_s16(x + 2 * i);
		acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(v), vget_low_s16(v)));
		acc1 = vpadalq_s32(acc1, vmull_s16(vget_high_s16(v), vget_high_s16(v)));
	}
	int64x2_t acc = vaddq_s64(acc0, acc1);
	uint64_t r = (uint64_t)(vgetq_lane_s64(acc, 0) + vgetq_lane_s64(acc, 1));
	for(uint32_t i = n4; i < n; i++) {
		int32_t si = x[2 * i];
		int32_t sq = x[2 * i + 1];
		r += (uint64_t)((int64_t)si * si + (int64_t)sq * sq);
	}
	return r;
}

void vsg_f32_to_cs16(const float *x, int16_t *dst, uint32_t n_elems) {
	uint32_t n8 = n_elems & ~7u;
	for(uint32_t i = 0; i < n8; i += 8) {
		int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), 32768.0f));
		int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), 32768.0f));
		vst1q_s16(dst + i, vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
	}
	for(uint32_t i = n8; i < n_elems; i++) {
		long v = lrintf(x[i] * 32768.0f);
		if(v > 32767) {
			v = 32767;
		}
		if(v < -32768) {
			v = -32768;
		}
		dst[i] = (int16_t)v;
	}
}

void vsg_cs16_to_f32(const int16_t *x, float *dst, uint32_t n_elems) {
	uint32_t n8 = n_elems & ~7u;
	for(uint32_t i = 0; i < n8; i += 8) {
		int16x8_t v = vld1q_s16(x + i);
		vst1q_f32(dst + i, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), 1.0f / 32768.0f));
		vst1q_f32(dst + i + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), 1.0f / 32768.0f));
	}
	for(uint32_t i = n8; i < n_elems; i++) {
		dst[i] = (float)x[i] * (1.0f / 32768.0f);
	}
}

void vsg_vfill_zero(int16_t *dst, uint32_t n_elems) {
	memset(dst, 0, (size_t)n_elems * 2);
}
