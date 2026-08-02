// Test-only reference model: independent per-sample implementations of every sample-domain kernel,
// written straight from the semantics documented in vsg.h. The suite enforces bit-equality between
// these and the NEON kernels. Not part of libvsg.
#include <string.h>
#include <math.h>
#include "../src/vsg_internal.h"
#include "ref.h"

void ref_nco_gen(struct vsg_nco *st, const int16_t *src, int16_t *dst, uint32_t n, int32_t ddphase, int16_t gain_q15) {
	uint32_t phase = st->phase;
	uint32_t dphase = st->dphase;
	uint32_t dd = (uint32_t)ddphase;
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

void ref_cexp_block(const uint32_t *phase, int16_t *dst, uint32_t n, int16_t gain_q15) {
	for(uint32_t i = 0; i < n; i++) {
		int16_t ri, rq;
		vsg_cexp1(phase[i], &ri, &rq);
		dst[2 * i] = vsg_q15mul(ri, gain_q15);
		dst[2 * i + 1] = vsg_q15mul(rq, gain_q15);
	}
}

void ref_shape_osc(struct vsg_osc *st, const int16_t *lut, int16_t *dst, uint32_t n) {
	for(uint32_t i = 0; i < n; i++) {
		uint32_t idx = st->phase >> 22;
		int32_t frac = (int32_t)((st->phase >> 7) & 0x7FFF);
		dst[i] = (int16_t)(lut[2 * idx] + (((int32_t)lut[2 * idx + 1] * frac + 16384) >> 15));
		st->phase += st->dphase;
	}
}

void ref_env_mul(const int16_t *x, const int16_t *env_q14, int16_t *dst, uint32_t n) {
	for(uint32_t i = 0; i < n; i++) {
		dst[2 * i] = vsg_rshr_sat16((int64_t)x[2 * i] * env_q14[i], 14);
		dst[2 * i + 1] = vsg_rshr_sat16((int64_t)x[2 * i + 1] * env_q14[i], 14);
	}
}

void ref_env_am(const int16_t *x, const int16_t *shape_q15, int16_t offset_q14, int16_t depth_q14, int16_t *dst, uint32_t n) {
	for(uint32_t i = 0; i < n; i++) {
		int32_t e = vsg_sat16((int32_t)offset_q14 + vsg_q15mul(depth_q14, shape_q15[i]));
		dst[2 * i] = vsg_rshr_sat16((int64_t)x[2 * i] * e, 14);
		dst[2 * i + 1] = vsg_rshr_sat16((int64_t)x[2 * i + 1] * e, 14);
	}
}

void ref_pm_exp(struct vsg_pm *st, const int16_t *freq_q15, int16_t *dst, uint32_t n, uint32_t k_dev, int16_t gain_q15) {
	uint32_t phase = st->phase;
	for(uint32_t i = 0; i < n; i++) {
		int32_t step = (int32_t)(((int64_t)freq_q15[i] * (int64_t)k_dev) >> 15);
		phase += (uint32_t)step;
		int16_t ri, rq;
		vsg_cexp1(phase, &ri, &rq);
		dst[2 * i] = vsg_q15mul(ri, gain_q15);
		dst[2 * i + 1] = vsg_q15mul(rq, gain_q15);
	}
	st->phase = phase;
}

void ref_firinterp_cc(struct vsg_firinterp *f, const int16_t *syms, uint32_t nsym, int16_t *dst) {
	uint32_t hn = f->ntaps_pp - 1;
	memcpy(f->work, f->hist, hn * 4);
	memcpy(f->work + hn * 2, syms, (size_t)nsym * 4);
	vsg_firinterp_cc_rows(f, 0, nsym, dst);
	memcpy(f->hist, f->work + nsym * 2, hn * 4);
	if(f->oq_stagger) {
		vsg_firinterp_oq_apply(f, dst, nsym * f->L);
	}
}

void ref_firinterp_rr(struct vsg_firinterp *f, const int16_t *in, uint32_t n, int16_t *dst) {
	uint32_t hn = f->ntaps_pp - 1;
	memcpy(f->work, f->hist, hn * 2);
	memcpy(f->work + hn, in, (size_t)n * 2);
	vsg_firinterp_rr_rows(f, 0, n, dst);
	memcpy(f->hist, f->work + n, hn * 2);
}

void ref_tx_playback(struct vsg_txpb *st, int16_t *dst, uint32_t n) {
	uint32_t period = st->period ? st->period : st->ring_len;
	uint32_t rl = (st->ring_len < period) ? st->ring_len : period;
	if(st->pos >= period) {
		st->pos = 0;
	}
	int rot = (st->rot_phase != 0 || st->rot_dphase != 0);

	for(uint32_t i = 0; i < n; i++) {
		int32_t xi = 0;
		int32_t xq = 0;
		if(st->gate_on && st->pos < rl) {
			xi = st->ring[2 * st->pos];
			xq = st->ring[2 * st->pos + 1];
		}
		if(st->conj) {
			xq = (xq == -32768) ? 32767 : -xq;
		}
		int16_t yi, yq;
		if(rot) {
			int16_t ri, rq;
			vsg_cexp1(st->rot_phase, &ri, &rq);
			ri = vsg_q15mul(ri, st->gain_q15);
			rq = vsg_q15mul(rq, st->gain_q15);
			yi = vsg_rshr_sat16((int64_t)xi * ri - (int64_t)xq * rq, 15);
			yq = vsg_rshr_sat16((int64_t)xi * rq + (int64_t)xq * ri, 15);
		} else {
			yi = vsg_q15mul((int16_t)xi, st->gain_q15);
			yq = vsg_q15mul((int16_t)xq, st->gain_q15);
		}
		int16_t oi = vsg_rshr_sat16((int64_t)st->m_q14[0] * yi + (int64_t)st->m_q14[1] * yq, 14);
		int16_t oq = vsg_rshr_sat16((int64_t)st->m_q14[2] * yi + (int64_t)st->m_q14[3] * yq, 14);
		dst[2 * i] = vsg_sat16((int32_t)oi + st->dc_i);
		dst[2 * i + 1] = vsg_sat16((int32_t)oq + st->dc_q);
		st->rot_phase += st->rot_dphase;
		st->pos++;
		if(st->pos == period) {
			st->pos = 0;
		}
	}
}

// ------------------------------------------------------------------ K-R7 FFT (scalar mirror)

static int16_t ref_fft_narrow(int32_t v, int sh) {
	return sh ? vsg_rshr_sat16(v, (unsigned)sh) : vsg_sat16(v);
}

static void ref_fft_cmul(int16_t ar, int16_t ai, int16_t wr, int16_t wi, int16_t *or_, int16_t *oi) {
	*or_ = vsg_rshr_sat16((int64_t)ar * wr - (int64_t)ai * wi, 15);
	*oi = vsg_rshr_sat16((int64_t)ar * wi + (int64_t)ai * wr, 15);
}

void ref_fft_run(struct vsg_fft_plan *p, int16_t *buf, int *block_exp) {
	uint32_t n = p->n;
	int e = 0;
	int16_t *x = buf;
	int16_t *y = p->tmp;
	const int16_t *tw = p->tw;
	uint32_t s = 1;
	uint32_t nc = n;

	while(nc >= 4) {
		uint32_t n1 = nc / 4;
		int sh = vsg_fft_stage_shift(ref_vmax_abs(x, 2 * n), 1);
		e += sh;
		const int16_t *w1 = tw;
		const int16_t *w2 = tw + 2 * n1;
		const int16_t *w3 = tw + 4 * n1;
		for(uint32_t j = 0; j < n1; j++) {
			for(uint32_t q = 0; q < s; q++) {
				const int16_t *a = x + 2 * (q + s * j);
				const int16_t *b = x + 2 * (q + s * (j + n1));
				const int16_t *c = x + 2 * (q + s * (j + 2 * n1));
				const int16_t *d = x + 2 * (q + s * (j + 3 * n1));
				int32_t apcr = (int32_t)a[0] + c[0];
				int32_t apci = (int32_t)a[1] + c[1];
				int32_t amcr = (int32_t)a[0] - c[0];
				int32_t amci = (int32_t)a[1] - c[1];
				int32_t bpdr = (int32_t)b[0] + d[0];
				int32_t bpdi = (int32_t)b[1] + d[1];
				int32_t jbdr = (int32_t)d[1] - b[1];
				int32_t jbdi = (int32_t)b[0] - d[0];
				if(p->inverse) {
					jbdr = -jbdr;
					jbdi = -jbdi;
				}
				int16_t t0r = ref_fft_narrow(apcr + bpdr, sh);
				int16_t t0i = ref_fft_narrow(apci + bpdi, sh);
				int16_t t1r = ref_fft_narrow(amcr - jbdr, sh);
				int16_t t1i = ref_fft_narrow(amci - jbdi, sh);
				int16_t t2r = ref_fft_narrow(apcr - bpdr, sh);
				int16_t t2i = ref_fft_narrow(apci - bpdi, sh);
				int16_t t3r = ref_fft_narrow(amcr + jbdr, sh);
				int16_t t3i = ref_fft_narrow(amci + jbdi, sh);
				int16_t *y0 = y + 2 * (q + s * 4 * j);
				y0[0] = t0r;
				y0[1] = t0i;
				ref_fft_cmul(t1r, t1i, w1[2 * j], w1[2 * j + 1], &y0[2 * s], &y0[2 * s + 1]);
				ref_fft_cmul(t2r, t2i, w2[2 * j], w2[2 * j + 1], &y0[4 * s], &y0[4 * s + 1]);
				ref_fft_cmul(t3r, t3i, w3[2 * j], w3[2 * j + 1], &y0[6 * s], &y0[6 * s + 1]);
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
		int sh = vsg_fft_stage_shift(ref_vmax_abs(x, 2 * n), 0);
		e += sh;
		for(uint32_t q = 0; q < s; q++) {
			const int16_t *a = x + 2 * q;
			const int16_t *b = x + 2 * (q + s);
			y[2 * q] = ref_fft_narrow((int32_t)a[0] + b[0], sh);
			y[2 * q + 1] = ref_fft_narrow((int32_t)a[1] + b[1], sh);
			y[2 * (q + s)] = ref_fft_narrow((int32_t)a[0] - b[0], sh);
			y[2 * (q + s) + 1] = ref_fft_narrow((int32_t)a[1] - b[1], sh);
		}
		int16_t *sw = x;
		x = y;
		y = sw;
	}
	if(x != buf) {
		memcpy(buf, x, (size_t)n * 4);
	}
	*block_exp = e;
}

// ------------------------------------------------------------------ K-R6 fir_cc (scalar mirror)

void ref_fircc_run(struct vsg_fircc *f, const int16_t *x, uint32_t n, int16_t *dst) {
	uint32_t hn = f->ntaps - 1;
	memcpy(f->work, f->hist, hn * 4);
	memcpy(f->work + hn * 2, x, (size_t)n * 4);
	vsg_fircc_rows(f, 0, n, dst);
	memcpy(f->hist, f->work + n * 2, hn * 4);
}

// ------------------------------------------------------------------ K-R8 noise_add (scalar mirror)

void ref_noise_add(struct vsg_noise *st, const int16_t *x, int16_t *dst, uint32_t n, int16_t gain_q15) {
	uint32_t mask = st->len - 1;
	uint32_t pos = vsg_rng_u32(&st->rng) & mask;
	for(uint32_t i = 0; i < n; i++) {
		const int16_t *np = st->pool + (size_t)pos * 2;
		int16_t ni = vsg_q15mul(np[0], gain_q15);
		int16_t nq = vsg_q15mul(np[1], gain_q15);
		if(x) {
			dst[2 * i] = vsg_sat16((int32_t)x[2 * i] + ni);
			dst[2 * i + 1] = vsg_sat16((int32_t)x[2 * i + 1] + nq);
		} else {
			dst[2 * i] = ni;
			dst[2 * i + 1] = nq;
		}
		pos = (pos + 1) & mask;
	}
	st->pos = pos;
}

// ------------------------------------------------------------------ K-C8 phase noise (scalar mirror)

void ref_pnoise_run(struct vsg_pnoise *st, const int16_t *x, int16_t *dst, uint32_t n) {
	uint32_t mask = st->len - 1;
	uint32_t pos = vsg_rng_u32(&st->rng) & mask;
	int64_t y = st->y;
	for(uint32_t i = 0; i < n; i++) {
		int64_t d = ((int64_t)st->pool[pos] << 15) - y;
		pos = (pos + 1) & mask;
		y += ((int64_t)st->alpha_q31 * d + (1ll << 30)) >> 31;
		uint32_t ph = (uint32_t)(int64_t)((y * st->g_q24) >> 24);
		int16_t ri, rq;
		vsg_cexp1(ph, &ri, &rq);
		dst[2 * i] = vsg_rshr_sat16((int64_t)x[2 * i] * ri - (int64_t)x[2 * i + 1] * rq, 15);
		dst[2 * i + 1] = vsg_rshr_sat16((int64_t)x[2 * i] * rq + (int64_t)x[2 * i + 1] * ri, 15);
	}
	st->pos = pos;
	st->y = y;
}

void ref_vscale(const int16_t *x, int16_t *dst, uint32_t n_elems, int16_t gain_q15) {
	for(uint32_t i = 0; i < n_elems; i++) {
		dst[i] = vsg_q15mul(x[i], gain_q15);
	}
}

void ref_vconj(const int16_t *x, int16_t *dst, uint32_t n) {
	for(uint32_t i = 0; i < n; i++) {
		dst[2 * i] = x[2 * i];
		int16_t q = x[2 * i + 1];
		dst[2 * i + 1] = (q == -32768) ? 32767 : (int16_t)(-q);
	}
}

void ref_vadd(const int16_t *a, const int16_t *b, int16_t *dst, uint32_t n_elems) {
	for(uint32_t i = 0; i < n_elems; i++) {
		dst[i] = vsg_sat16((int32_t)a[i] + b[i]);
	}
}

int16_t ref_vmax_abs(const int16_t *x, uint32_t n_elems) {
	int16_t m = 0;
	for(uint32_t i = 0; i < n_elems; i++) {
		int16_t a = (x[i] == -32768) ? 32767 : (int16_t)((x[i] < 0) ? -x[i] : x[i]);
		if(a > m) {
			m = a;
		}
	}
	return m;
}

uint64_t ref_vpow_sum(const int16_t *x, uint32_t n) {
	uint64_t acc = 0;
	for(uint32_t i = 0; i < n; i++) {
		int32_t si = x[2 * i];
		int32_t sq = x[2 * i + 1];
		acc += (uint64_t)((int64_t)si * si + (int64_t)sq * sq);
	}
	return acc;
}

void ref_f32_to_cs16(const float *x, int16_t *dst, uint32_t n_elems) {
	for(uint32_t i = 0; i < n_elems; i++) {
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

void ref_cs16_to_f32(const int16_t *x, float *dst, uint32_t n_elems) {
	for(uint32_t i = 0; i < n_elems; i++) {
		dst[i] = (float)x[i] * (1.0f / 32768.0f);
	}
}
