// K-S10 ofdm_grid + K-S11 ofdm_asm. Frame-time code (spec: scalar is fine).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

// ------------------------------------------------------------------ K-S10 ofdm_grid

void vsg_ofdm_grid_fill(int16_t *grid, uint32_t nsym, uint32_t nfft, uint32_t guard_lo, uint32_t guard_hi, uint32_t null_dc,
			const struct vsg_ofdm_res *res, uint32_t nres) {
	memset(grid, 0, (size_t)nsym * nfft * 4);

	for(uint32_t r = 0; r < nres; r++) {
		const struct vsg_ofdm_res *rs = &res[r];
		if(!rs->enabled) {
			continue;
		}
		uint64_t bitpos = 0;
		uint32_t iqpos = 0;
		struct vsg_mapstate ms = { 0 };
		// per-symbol batch buffers (bins scattered afterwards); grid rows cap at nfft 4096
		int16_t symbuf[2 * 4096];
		uint8_t bitbuf[4096 + 8];	// +8: K-S2 reads a 64-bit window past the last bit

		for(uint32_t sym = rs->sym0; sym <= rs->sym1 && sym < nsym; sym++) {
			uint32_t nsc = rs->nsc;
			if(rs->is_iq) {
				for(uint32_t t = 0; t < nsc; t++) {
					symbuf[2 * t] = rs->iq[2 * (iqpos % rs->niq)];
					symbuf[2 * t + 1] = rs->iq[2 * (iqpos % rs->niq) + 1];
					iqpos++;
				}
			} else if(rs->pn) {
				// one PN draw + one mapper pass for the whole symbol
				vsg_pn_gen(rs->pn, bitbuf, nsc * rs->mt->bps);
				vsg_map_bits(rs->mt, bitbuf, 0, nsc, &ms, symbuf);
			} else {
				// custom bits, cycled into a contiguous run then mapped in one pass
				uint32_t need = nsc * rs->mt->bps;
				for(uint32_t b = 0; b < need; b++) {
					uint64_t src = (bitpos + b) % rs->nbits;
					if((b & 7) == 0) {
						bitbuf[b / 8] = 0;
					}
					bitbuf[b / 8] |= (uint8_t)(((rs->bits[src / 8] >> (src % 8)) & 1) << (b % 8));
				}
				vsg_map_bits(rs->mt, bitbuf, 0, nsc, &ms, symbuf);
				bitpos += need;
			}
			int16_t *grow = grid + (size_t)sym * nfft * 2;
			for(uint32_t t = 0; t < nsc; t++) {
				uint32_t bin = (uint32_t)((rs->sc[t] + (int32_t)nfft) % (int32_t)nfft);
				grow[2 * bin] = vsg_q15mul(symbuf[2 * t], rs->scalar_q15);
				grow[2 * bin + 1] = vsg_q15mul(symbuf[2 * t + 1], rs->scalar_q15);
			}
		}
	}

	// null guards and DC last (spec: after all resources)
	for(uint32_t sym = 0; sym < nsym; sym++) {
		int16_t *g = grid + (size_t)sym * nfft * 2;
		if(null_dc) {
			g[0] = 0;
			g[1] = 0;
		}
		// guard_lo bins at the most negative frequencies, guard_hi at the most positive
		for(uint32_t b = 0; b < guard_lo; b++) {
			uint32_t bin = nfft / 2 + b;
			g[2 * bin] = 0;
			g[2 * bin + 1] = 0;
		}
		for(uint32_t b = 0; b < guard_hi; b++) {
			uint32_t bin = nfft / 2 - 1 - b;
			g[2 * bin] = 0;
			g[2 * bin + 1] = 0;
		}
	}
}

// ------------------------------------------------------------------ K-S11 ofdm_asm

int vsg_ofdm_asm_init(struct vsg_ofdm_asm *a, uint32_t nfft, uint32_t cp_len, uint32_t win_len, int norm_exp) {
	if(win_len > cp_len || cp_len > nfft || nfft == 0) {
		return -1;
	}
	memset(a, 0, sizeof(*a));
	a->nfft = nfft;
	a->cp_len = cp_len;
	a->win_len = win_len;
	a->norm_exp = norm_exp;
	if(win_len) {
		a->win = malloc((size_t)win_len * sizeof(int16_t));
		a->tail = calloc((size_t)win_len * 2, sizeof(int16_t));
		if(!a->win || !a->tail) {
			vsg_ofdm_asm_free(a);
			return -1;
		}
		for(uint32_t i = 0; i < win_len; i++) {
			// raised-cosine rising edge, 0..1 over win_len
			a->win[i] = (int16_t)lrint(32767.0 * 0.5 * (1.0 - cos(M_PI * ((double)i + 0.5) / (double)win_len)));
		}
	}
	return 0;
}

void vsg_ofdm_asm_free(struct vsg_ofdm_asm *a) {
	free(a->win);
	free(a->tail);
	memset(a, 0, sizeof(*a));
}

// normalize one value by (block_exp - norm_exp) and window weight w_q15 (32767 = pass)
static inline int16_t vsg_oa_val(int16_t v, int sh, int32_t w_q15) {
	int32_t s;
	if(sh >= 0) {
		s = vsg_sat16((int32_t)v << sh);	// saturating up-shift (symbol louder than norm_exp planned for)
	} else {
		s = vsg_rshr_sat16((int64_t)v, (unsigned)(-sh));
	}
	if(w_q15 == 32767) {
		return (int16_t)s;
	}
	return vsg_rshr_sat16((int64_t)s * w_q15, 15);
}

uint32_t vsg_ofdm_asm_symbol(struct vsg_ofdm_asm *a, const int16_t *sym, int block_exp, int16_t *dst) {
	uint32_t nfft = a->nfft;
	uint32_t cp = a->cp_len;
	uint32_t wl = a->win_len;
	int sh = block_exp - a->norm_exp;
	uint32_t total = cp + nfft;

	// extended symbol layout: [sym[nfft-cp..] (the CP) | sym[0..nfft-1]]; only the first wl samples
	// (window + tail OLA) and the saved falling edge need per-sample math — the body is a straight
	// copy when the exponent already matches (the common case after the first symbol).
	const int16_t *cps = sym + 2 * (nfft - (cp % nfft));
	for(uint32_t i = 0; i < wl; i++) {
		int16_t vi = vsg_sat16((int32_t)vsg_oa_val(cps[2 * i], sh, a->win[i]) + a->tail[2 * i]);
		int16_t vq = vsg_sat16((int32_t)vsg_oa_val(cps[2 * i + 1], sh, a->win[i]) + a->tail[2 * i + 1]);
		dst[2 * i] = vi;
		dst[2 * i + 1] = vq;
	}
	if(sh == 0) {
		memcpy(dst + 2 * wl, cps + 2 * wl, (size_t)(cp - wl) * 4);
		memcpy(dst + 2 * cp, sym, (size_t)nfft * 4);
	} else {
		for(uint32_t i = wl; i < cp; i++) {
			dst[2 * i] = vsg_oa_val(cps[2 * i], sh, 32767);
			dst[2 * i + 1] = vsg_oa_val(cps[2 * i + 1], sh, 32767);
		}
		for(uint32_t i = 0; i < nfft; i++) {
			dst[2 * (cp + i)] = vsg_oa_val(sym[2 * i], sh, 32767);
			dst[2 * (cp + i) + 1] = vsg_oa_val(sym[2 * i + 1], sh, 32767);
		}
	}
	// save the falling-edge tail (cyclic continuation = sym[0..wl-1], windowed down)
	for(uint32_t j = 0; j < wl; j++) {
		int32_t w = a->win[wl - 1 - j];
		a->tail[2 * j] = vsg_oa_val(sym[2 * j], sh, w);
		a->tail[2 * j + 1] = vsg_oa_val(sym[2 * j + 1], sh, w);
	}
	a->have_tail = wl ? 1 : 0;
	return total;
}

uint32_t vsg_ofdm_asm_flush(struct vsg_ofdm_asm *a, int16_t *dst) {
	if(!a->have_tail) {
		return 0;
	}
	memcpy(dst, a->tail, (size_t)a->win_len * 4);
	memset(a->tail, 0, (size_t)a->win_len * 4);
	a->have_tail = 0;
	return a->win_len;
}
