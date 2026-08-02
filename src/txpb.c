// K-R9 tx_playback — the fused real-time output pass (the only kernel with a deadline).
// One memory pass DDR ring -> dst with conj / rotate*gain / 2x2 I/Q imbalance / DC / gate / period
// pad fused in. Exact semantics documented in vsg.h. Run on a dedicated core; everything here is a
// straight multiply-accumulate chain per sample.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include "vsg_internal.h"

struct vsg_txpb_consts {
	int16x4_t gain;
	int16x4_t m0, m1, m2, m3;
	int16x4_t dci, dcq;
};

// imbalance + dc on 4 complex samples (i4, q4) -> interleaved store
static inline void vsg_txpb_imb_store(const struct vsg_txpb_consts *c, int16x4_t i4, int16x4_t q4, int16_t *dst) {
	int32x4_t ai = vmlal_s16(vmull_s16(i4, c->m0), q4, c->m1);
	int32x4_t aq = vmlal_s16(vmull_s16(i4, c->m2), q4, c->m3);
	int16x4x2_t o;
	o.val[0] = vqadd_s16(vqrshrn_n_s32(ai, 14), c->dci);
	o.val[1] = vqadd_s16(vqrshrn_n_s32(aq, 14), c->dcq);
	vst2_s16(dst, o);
}

// per-sample tail, replicating the vector math exactly
static void vsg_txpb_sig_tail(struct vsg_txpb *st, const int16_t *src, int16_t *dst, uint32_t n, int rot) {
	for(uint32_t i = 0; i < n; i++) {
		int32_t xi = src[2 * i];
		int32_t xq = src[2 * i + 1];
		if(st->conj) {
			xq = -xq;
			if(xq > 32767) {
				xq = 32767;
			}
		}
		int16_t yi, yq;
		if(rot) {
			int16_t ri, rq;
			vsg_cexp1(st->rot_phase, &ri, &rq);
			ri = vsg_q15mul(ri, st->gain_q15);
			rq = vsg_q15mul(rq, st->gain_q15);
			yi = vsg_rshr_sat16((int64_t)xi * ri - (int64_t)xq * rq, 15);
			yq = vsg_rshr_sat16((int64_t)xi * rq + (int64_t)xq * ri, 15);
			st->rot_phase += st->rot_dphase;
		} else {
			yi = vsg_q15mul(vsg_sat16(xi), st->gain_q15);
			yq = vsg_q15mul(vsg_sat16(xq), st->gain_q15);
		}
		int16_t oi = vsg_rshr_sat16((int64_t)st->m_q14[0] * yi + (int64_t)st->m_q14[1] * yq, 14);
		int16_t oq = vsg_rshr_sat16((int64_t)st->m_q14[2] * yi + (int64_t)st->m_q14[3] * yq, 14);
		dst[2 * i] = vsg_sat16((int32_t)oi + st->dc_i);
		dst[2 * i + 1] = vsg_sat16((int32_t)oq + st->dc_q);
	}
}

// signal segment: ring[pos .. pos+n) is contiguous (caller segments at ring/period boundaries).
// The rot path runs 8 samples per iteration as two independent 4-lane chains — the cexp gathers
// and mix/imbalance chains of the two halves overlap in the in-order pipeline (measured ~30%
// faster than the 4-wide version on the A53).
static void vsg_txpb_signal(struct vsg_txpb *st, const struct vsg_txpb_consts *c, const int16_t *src, int16_t *dst, uint32_t n) {
	int rot = (st->rot_phase != 0 || st->rot_dphase != 0);
	uint32_t done;

	if(rot) {
		uint32_t phase = st->rot_phase;
		uint32_t dphase = st->rot_dphase;
		uint32_t n8 = n & ~7u;
		uint32_t pinit[4] = { phase, phase + dphase, phase + 2 * dphase, phase + 3 * dphase };
		uint32x4_t p = vld1q_u32(pinit);
		uint32x4_t p2 = vaddq_u32(p, vdupq_n_u32(4 * dphase));
		uint32x4_t step8 = vdupq_n_u32(8 * dphase);
		for(uint32_t i = 0; i < n8; i += 8) {
			vsg_cexp4_t ra = vsg_cexp4(p);
			vsg_cexp4_t rb = vsg_cexp4(p2);
			int16x4_t ria = vqrdmulh_s16(ra.i, c->gain);
			int16x4_t rqa = vqrdmulh_s16(ra.q, c->gain);
			int16x4_t rib = vqrdmulh_s16(rb.i, c->gain);
			int16x4_t rqb = vqrdmulh_s16(rb.q, c->gain);

			int16x4x2_t sa = vld2_s16(src + 2 * i);
			int16x4x2_t sb = vld2_s16(src + 2 * i + 8);
			if(st->conj) {
				sa.val[1] = vqneg_s16(sa.val[1]);
				sb.val[1] = vqneg_s16(sb.val[1]);
			}
			int32x4_t rea = vmlsl_s16(vmull_s16(sa.val[0], ria), sa.val[1], rqa);
			int32x4_t ima = vmlal_s16(vmull_s16(sa.val[0], rqa), sa.val[1], ria);
			int32x4_t reb = vmlsl_s16(vmull_s16(sb.val[0], rib), sb.val[1], rqb);
			int32x4_t imb = vmlal_s16(vmull_s16(sb.val[0], rqb), sb.val[1], rib);
			vsg_txpb_imb_store(c, vqrshrn_n_s32(rea, 15), vqrshrn_n_s32(ima, 15), dst + 2 * i);
			vsg_txpb_imb_store(c, vqrshrn_n_s32(reb, 15), vqrshrn_n_s32(imb, 15), dst + 2 * i + 8);
			p = vaddq_u32(p, step8);
			p2 = vaddq_u32(p2, step8);
		}
		st->rot_phase = phase + n8 * dphase;
		done = n8;
	} else {
		uint32_t n4 = n & ~3u;
		for(uint32_t i = 0; i < n4; i += 4) {
			int16x4x2_t s = vld2_s16(src + 2 * i);
			if(st->conj) {
				s.val[1] = vqneg_s16(s.val[1]);
			}
			int16x4_t yi = vqrdmulh_s16(s.val[0], c->gain);
			int16x4_t yq = vqrdmulh_s16(s.val[1], c->gain);
			vsg_txpb_imb_store(c, yi, yq, dst + 2 * i);
		}
		done = n4;
	}
	if(n != done) {
		vsg_txpb_sig_tail(st, src + 2 * done, dst + 2 * done, n - done, rot);
	}
}

// pad / gated regions: signal is exactly 0 -> output is exactly (dc_i, dc_q); the rotator phase
// still advances (time keeps passing at the DAC)
static void vsg_txpb_dcfill(struct vsg_txpb *st, int16_t *dst, uint32_t n) {
	int16x4x2_t o;
	o.val[0] = vdup_n_s16(st->dc_i);
	o.val[1] = vdup_n_s16(st->dc_q);
	uint32_t n4 = n & ~3u;
	for(uint32_t i = 0; i < n4; i += 4) {
		vst2_s16(dst + 2 * i, o);
	}
	for(uint32_t i = n4; i < n; i++) {
		dst[2 * i] = st->dc_i;
		dst[2 * i + 1] = st->dc_q;
	}
	st->rot_phase += n * st->rot_dphase;
}

void vsg_tx_playback(struct vsg_txpb *st, int16_t *dst, uint32_t n) {
	uint32_t period = st->period ? st->period : st->ring_len;
	uint32_t rl = (st->ring_len < period) ? st->ring_len : period;
	if(st->pos >= period) {
		st->pos = 0;
	}
	struct vsg_txpb_consts c;
	c.gain = vdup_n_s16(st->gain_q15);
	c.m0 = vdup_n_s16(st->m_q14[0]);
	c.m1 = vdup_n_s16(st->m_q14[1]);
	c.m2 = vdup_n_s16(st->m_q14[2]);
	c.m3 = vdup_n_s16(st->m_q14[3]);
	c.dci = vdup_n_s16(st->dc_i);
	c.dcq = vdup_n_s16(st->dc_q);

	while(n) {
		uint32_t pos = st->pos;
		uint32_t chunk;
		if(!st->gate_on) {
			chunk = (n < period - pos) ? n : period - pos;
			vsg_txpb_dcfill(st, dst, chunk);
		} else if(pos < rl) {
			chunk = rl - pos;
			if(chunk > n) {
				chunk = n;
			}
			vsg_txpb_signal(st, &c, st->ring + (size_t)pos * 2, dst, chunk);
		} else {
			chunk = (n < period - pos) ? n : period - pos;
			vsg_txpb_dcfill(st, dst, chunk);
		}
		pos += chunk;
		if(pos == period) {
			pos = 0;
		}
		st->pos = pos;
		dst += (size_t)chunk * 2;
		n -= chunk;
	}
}
