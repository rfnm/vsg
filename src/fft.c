// K-R7 fft_i16 / ifft_i16 — fixed-point Stockham autosort FFT, radix-4 with a final radix-2 stage
// for odd powers, Q15 twiddles, block-floating-point via per-stage max scan + 0..2 bit downshift.
//
// Stage math (forward), DIF radix-4, run length s, twiddle groups n1 = n_cur/4:
//   apc = a + c, amc = a - c, bpd = b + d, jbd = i*(b - d)
//   y[4p]   = narrow(apc + bpd)             y[4p+1] = w1 * narrow(amc - jbd)
//   y[4p+2] = w2 * narrow(apc - bpd)        y[4p+3] = w3 * narrow(amc + jbd)
// narrow = round-half-up shift by the stage shift then saturate (SQRSHL/SQMOVN semantics);
// twiddle multiply is int16 x int16 with vqrshrn-by-15 rounding, exactly as K-R1's mix.
// Inverse: conjugated twiddles and the jbd terms swap. tests/ref.c re-implements this scalar and
// the suite enforces bit-equality; accuracy is checked against a double-precision DFT.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

// stage shift from pre-scan max: radix-4 grows sums by <= 4, radix-2 by <= 2
int vsg_fft_stage_shift(int16_t maxv, int radix4) {
	if(radix4) {
		if(maxv <= 8191) {
			return 0;
		}
		if(maxv <= 16383) {
			return 1;
		}
		return 2;
	}
	if(maxv <= 16383) {
		return 0;
	}
	return 1;
}

static inline int16_t vsg_fft_narrow(int32_t v, int sh) {
	return sh ? vsg_rshr_sat16(v, (unsigned)sh) : vsg_sat16(v);
}

static inline void vsg_fft_cmul(int16_t ar, int16_t ai, int16_t wr, int16_t wi, int16_t *or_, int16_t *oi) {
	*or_ = vsg_rshr_sat16((int64_t)ar * wr - (int64_t)ai * wi, 15);
	*oi = vsg_rshr_sat16((int64_t)ar * wi + (int64_t)ai * wr, 15);
}

int vsg_fft_init(struct vsg_fft_plan *p, uint32_t log2n, int inverse) {
	if(log2n < 6 || log2n > 12) {
		return -1;
	}
	memset(p, 0, sizeof(*p));
	p->log2n = log2n;
	p->n = 1u << log2n;
	p->inverse = inverse;

	// twiddle storage: for each radix-4 stage (n_cur = N, N/4, ...): 3 arrays of n_cur/4 complex
	uint32_t total = 0;
	for(uint32_t nc = p->n; nc >= 4; nc /= 4) {
		if(nc == 2) {
			break;
		}
		total += 3 * (nc / 4);
		if(nc / 4 == 2) {	// next would be the trivial radix-2 stage (twiddle-free)
			break;
		}
	}
	p->tw = aligned_alloc(16, (size_t)total * 4 + 16);
	p->tmp = aligned_alloc(16, (size_t)p->n * 4);
	if(!p->tw || !p->tmp) {
		vsg_fft_free(p);
		return -1;
	}
	double sgn = inverse ? 1.0 : -1.0;
	int16_t *t = p->tw;
	for(uint32_t nc = p->n; nc >= 4; nc /= 4) {
		uint32_t n1 = nc / 4;
		// layout per stage: w1[n1] then w2[n1] then w3[n1], each interleaved cs16
		for(uint32_t k = 1; k <= 3; k++) {
			for(uint32_t j = 0; j < n1; j++) {
				double a = sgn * 2.0 * M_PI * (double)(k * j) / (double)nc;
				t[2 * (n1 * (k - 1) + j)] = (int16_t)lrint(32767.0 * cos(a));
				t[2 * (n1 * (k - 1) + j) + 1] = (int16_t)lrint(32767.0 * sin(a));
			}
		}
		t += 3 * n1 * 2;
		if(n1 == 2 || n1 == 1) {
			break;
		}
	}
	return 0;
}

void vsg_fft_free(struct vsg_fft_plan *p) {
	free(p->tw);
	free(p->tmp);
	memset(p, 0, sizeof(*p));
}

// scan max |element| over 2n int16
int16_t vsg_fft_scan_max(const int16_t *x, uint32_t n2) {
	uint32_t n8 = n2 & ~7u;
	int16x8_t m = vdupq_n_s16(0);
	for(uint32_t i = 0; i < n8; i += 8) {
		m = vmaxq_s16(m, vqabsq_s16(vld1q_s16(x + i)));
	}
	int16_t r = vmaxvq_s16(m);
	for(uint32_t i = n8; i < n2; i++) {
		int16_t a = (x[i] == -32768) ? 32767 : (int16_t)((x[i] < 0) ? -x[i] : x[i]);
		if(a > r) {
			r = a;
		}
	}
	return r;
}

// one radix-4 butterfly on scalar values (shared by the s==anything scalar path)
static inline void vsg_fft_bf4(const struct vsg_fft_plan *p, int sh,
				int16_t axr, int16_t axi, int16_t bxr, int16_t bxi, int16_t cxr, int16_t cxi, int16_t dxr, int16_t dxi,
				const int16_t *w1, const int16_t *w2, const int16_t *w3,
				int16_t *y0, int16_t *y1, int16_t *y2, int16_t *y3) {
	int32_t apcr = (int32_t)axr + cxr;
	int32_t apci = (int32_t)axi + cxi;
	int32_t amcr = (int32_t)axr - cxr;
	int32_t amci = (int32_t)axi - cxi;
	int32_t bpdr = (int32_t)bxr + dxr;
	int32_t bpdi = (int32_t)bxi + dxi;
	int32_t jbdr = -((int32_t)bxi - dxi);	// i*(b-d): (-(bi-di), br-dr)
	int32_t jbdi = (int32_t)bxr - dxr;
	if(p->inverse) {
		jbdr = -jbdr;
		jbdi = -jbdi;
	}
	int16_t t0r = vsg_fft_narrow(apcr + bpdr, sh);
	int16_t t0i = vsg_fft_narrow(apci + bpdi, sh);
	int16_t t1r = vsg_fft_narrow(amcr - jbdr, sh);
	int16_t t1i = vsg_fft_narrow(amci - jbdi, sh);
	int16_t t2r = vsg_fft_narrow(apcr - bpdr, sh);
	int16_t t2i = vsg_fft_narrow(apci - bpdi, sh);
	int16_t t3r = vsg_fft_narrow(amcr + jbdr, sh);
	int16_t t3i = vsg_fft_narrow(amci + jbdi, sh);
	y0[0] = t0r;
	y0[1] = t0i;
	vsg_fft_cmul(t1r, t1i, w1[0], w1[1], &y1[0], &y1[1]);
	vsg_fft_cmul(t2r, t2i, w2[0], w2[1], &y2[0], &y2[1]);
	vsg_fft_cmul(t3r, t3i, w3[0], w3[1], &y3[0], &y3[1]);
}

// vector helpers: butterfly core on 4 complex lanes held as separate re/im int16x4
struct vsg_v4 {
	int16x4_t r, i;
};

static inline struct vsg_v4 vsg_fft_vnarrow(int32x4_t r, int32x4_t i, int32x4_t vsh) {
	struct vsg_v4 o;
	o.r = vqmovn_s32(vqrshlq_s32(r, vsh));
	o.i = vqmovn_s32(vqrshlq_s32(i, vsh));
	return o;
}

static inline struct vsg_v4 vsg_fft_vcmul(struct vsg_v4 a, int16x4_t wr, int16x4_t wi) {
	struct vsg_v4 o;
	o.r = vqrshrn_n_s32(vmlsl_s16(vmull_s16(a.r, wr), a.i, wi), 15);
	o.i = vqrshrn_n_s32(vmlal_s16(vmull_s16(a.r, wi), a.i, wr), 15);
	return o;
}

void vsg_fft_run(struct vsg_fft_plan *p, int16_t *buf, int *block_exp) {
	uint32_t n = p->n;
	int exp = 0;
	int16_t *x = buf;
	int16_t *y = p->tmp;
	const int16_t *tw = p->tw;
	uint32_t s = 1;
	uint32_t nc = n;

	while(nc >= 4) {
		uint32_t n1 = nc / 4;
		int sh = vsg_fft_stage_shift(vsg_fft_scan_max(x, 2 * s * nc), 1);
		exp += sh;
		int32x4_t vsh = vdupq_n_s32(-sh);
		const int16_t *w1 = tw;
		const int16_t *w2 = tw + 2 * n1;
		const int16_t *w3 = tw + 4 * n1;

		if(s == 1) {
			// contiguous in p: process 4 twiddle groups at once, outputs interleave via vst4q_s32
			uint32_t p4 = n1 & ~3u;
			for(uint32_t j = 0; j < p4; j += 4) {
				int16x4x2_t a = vld2_s16(x + 2 * j);
				int16x4x2_t b = vld2_s16(x + 2 * (j + n1));
				int16x4x2_t c = vld2_s16(x + 2 * (j + 2 * n1));
				int16x4x2_t d = vld2_s16(x + 2 * (j + 3 * n1));
				int32x4_t apcr = vaddl_s16(a.val[0], c.val[0]);
				int32x4_t apci = vaddl_s16(a.val[1], c.val[1]);
				int32x4_t amcr = vsubl_s16(a.val[0], c.val[0]);
				int32x4_t amci = vsubl_s16(a.val[1], c.val[1]);
				int32x4_t bpdr = vaddl_s16(b.val[0], d.val[0]);
				int32x4_t bpdi = vaddl_s16(b.val[1], d.val[1]);
				int32x4_t jbdr = vsubl_s16(d.val[1], b.val[1]);
				int32x4_t jbdi = vsubl_s16(b.val[0], d.val[0]);
				if(p->inverse) {
					jbdr = vnegq_s32(jbdr);
					jbdi = vnegq_s32(jbdi);
				}
				struct vsg_v4 t0 = vsg_fft_vnarrow(vaddq_s32(apcr, bpdr), vaddq_s32(apci, bpdi), vsh);
				struct vsg_v4 t1 = vsg_fft_vnarrow(vsubq_s32(amcr, jbdr), vsubq_s32(amci, jbdi), vsh);
				struct vsg_v4 t2 = vsg_fft_vnarrow(vsubq_s32(apcr, bpdr), vsubq_s32(apci, bpdi), vsh);
				struct vsg_v4 t3 = vsg_fft_vnarrow(vaddq_s32(amcr, jbdr), vaddq_s32(amci, jbdi), vsh);
				int16x4x2_t w1v = vld2_s16(w1 + 2 * j);
				int16x4x2_t w2v = vld2_s16(w2 + 2 * j);
				int16x4x2_t w3v = vld2_s16(w3 + 2 * j);
				struct vsg_v4 o1 = vsg_fft_vcmul(t1, w1v.val[0], w1v.val[1]);
				struct vsg_v4 o2 = vsg_fft_vcmul(t2, w2v.val[0], w2v.val[1]);
				struct vsg_v4 o3 = vsg_fft_vcmul(t3, w3v.val[0], w3v.val[1]);
				// each output complex as one int32 lane; vst4q interleaves y[4p+k]
				int32x4x4_t ov;
				ov.val[0] = vreinterpretq_s32_s16(vzip1q_s16(vcombine_s16(t0.r, t0.r), vcombine_s16(t0.i, t0.i)));
				ov.val[1] = vreinterpretq_s32_s16(vzip1q_s16(vcombine_s16(o1.r, o1.r), vcombine_s16(o1.i, o1.i)));
				ov.val[2] = vreinterpretq_s32_s16(vzip1q_s16(vcombine_s16(o2.r, o2.r), vcombine_s16(o2.i, o2.i)));
				ov.val[3] = vreinterpretq_s32_s16(vzip1q_s16(vcombine_s16(o3.r, o3.r), vcombine_s16(o3.i, o3.i)));
				vst4q_s32((int32_t *)(y + 8 * j), ov);
			}
			for(uint32_t j = p4; j < n1; j++) {
				vsg_fft_bf4(p, sh, x[2 * j], x[2 * j + 1], x[2 * (j + n1)], x[2 * (j + n1) + 1],
					x[2 * (j + 2 * n1)], x[2 * (j + 2 * n1) + 1], x[2 * (j + 3 * n1)], x[2 * (j + 3 * n1) + 1],
					w1 + 2 * j, w2 + 2 * j, w3 + 2 * j, y + 2 * 4 * j, y + 2 * (4 * j + 1), y + 2 * (4 * j + 2), y + 2 * (4 * j + 3));
			}
		} else {
			// s >= 4: q loop is contiguous, twiddles broadcast per group
			for(uint32_t j = 0; j < n1; j++) {
				int16x4_t w1r = vdup_n_s16(w1[2 * j]);
				int16x4_t w1i = vdup_n_s16(w1[2 * j + 1]);
				int16x4_t w2r = vdup_n_s16(w2[2 * j]);
				int16x4_t w2i = vdup_n_s16(w2[2 * j + 1]);
				int16x4_t w3r = vdup_n_s16(w3[2 * j]);
				int16x4_t w3i = vdup_n_s16(w3[2 * j + 1]);
				const int16_t *xa = x + 2 * s * j;
				const int16_t *xb = x + 2 * s * (j + n1);
				const int16_t *xc = x + 2 * s * (j + 2 * n1);
				const int16_t *xd = x + 2 * s * (j + 3 * n1);
				int16_t *y0 = y + 2 * s * 4 * j;
				for(uint32_t q = 0; q < s; q += 4) {
					int16x4x2_t a = vld2_s16(xa + 2 * q);
					int16x4x2_t b = vld2_s16(xb + 2 * q);
					int16x4x2_t c = vld2_s16(xc + 2 * q);
					int16x4x2_t d = vld2_s16(xd + 2 * q);
					int32x4_t apcr = vaddl_s16(a.val[0], c.val[0]);
					int32x4_t apci = vaddl_s16(a.val[1], c.val[1]);
					int32x4_t amcr = vsubl_s16(a.val[0], c.val[0]);
					int32x4_t amci = vsubl_s16(a.val[1], c.val[1]);
					int32x4_t bpdr = vaddl_s16(b.val[0], d.val[0]);
					int32x4_t bpdi = vaddl_s16(b.val[1], d.val[1]);
					int32x4_t jbdr = vsubl_s16(d.val[1], b.val[1]);
					int32x4_t jbdi = vsubl_s16(b.val[0], d.val[0]);
					if(p->inverse) {
						jbdr = vnegq_s32(jbdr);
						jbdi = vnegq_s32(jbdi);
					}
					struct vsg_v4 t0 = vsg_fft_vnarrow(vaddq_s32(apcr, bpdr), vaddq_s32(apci, bpdi), vsh);
					struct vsg_v4 t1 = vsg_fft_vnarrow(vsubq_s32(amcr, jbdr), vsubq_s32(amci, jbdi), vsh);
					struct vsg_v4 t2 = vsg_fft_vnarrow(vsubq_s32(apcr, bpdr), vsubq_s32(apci, bpdi), vsh);
					struct vsg_v4 t3 = vsg_fft_vnarrow(vaddq_s32(amcr, jbdr), vaddq_s32(amci, jbdi), vsh);
					struct vsg_v4 o1 = vsg_fft_vcmul(t1, w1r, w1i);
					struct vsg_v4 o2 = vsg_fft_vcmul(t2, w2r, w2i);
					struct vsg_v4 o3 = vsg_fft_vcmul(t3, w3r, w3i);
					int16x4x2_t st;
					st.val[0] = t0.r;
					st.val[1] = t0.i;
					vst2_s16(y0 + 2 * q, st);
					st.val[0] = o1.r;
					st.val[1] = o1.i;
					vst2_s16(y0 + 2 * (s + q), st);
					st.val[0] = o2.r;
					st.val[1] = o2.i;
					vst2_s16(y0 + 2 * (2 * s + q), st);
					st.val[0] = o3.r;
					st.val[1] = o3.i;
					vst2_s16(y0 + 2 * (3 * s + q), st);
				}
			}
		}
		tw += 6 * n1;
		int16_t *sw = x;
		x = y;
		y = sw;
		s *= 4;
		nc = n1;
	}

	if(nc == 2) {
		// final radix-2 stage: n1 = 1, twiddle-free, q loop = n/2 long
		int sh = vsg_fft_stage_shift(vsg_fft_scan_max(x, 2 * n), 0);
		exp += sh;
		int32x4_t vsh = vdupq_n_s32(-sh);
		const int16_t *xa = x;
		const int16_t *xb = x + s * 2;	// s == n/2 here
		for(uint32_t q = 0; q < s; q += 4) {
			int16x4x2_t a = vld2_s16(xa + 2 * q);
			int16x4x2_t b = vld2_s16(xb + 2 * q);
			struct vsg_v4 t0 = vsg_fft_vnarrow(vaddl_s16(a.val[0], b.val[0]), vaddl_s16(a.val[1], b.val[1]), vsh);
			struct vsg_v4 t1 = vsg_fft_vnarrow(vsubl_s16(a.val[0], b.val[0]), vsubl_s16(a.val[1], b.val[1]), vsh);
			int16x4x2_t st;
			st.val[0] = t0.r;
			st.val[1] = t0.i;
			vst2_s16(y + 2 * q, st);
			st.val[0] = t1.r;
			st.val[1] = t1.i;
			vst2_s16(y + 2 * (s + q), st);
		}
		int16_t *sw = x;
		x = y;
		y = sw;
	}

	if(x != buf) {
		memcpy(buf, x, (size_t)n * 4);
	}
	*block_exp = exp;
}
