// Generator layer: spec §5 mode -> kernel compositions. See vsg_modes.h.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"
#include "../include/vsg_modes.h"

#define VSG_GEN_CHUNK 1024	// internal unit for chunked chains (symbols for digmod/fsk)

static int vsg_gen_common(struct vsg_gen *g, enum vsg_gen_mode mode, int16_t level) {
	memset(g, 0, sizeof(*g));
	g->mode = mode;
	g->level_q15 = level;
	g->chunk = VSG_GEN_CHUNK;
	return 0;
}

static int vsg_gen_scratch(struct vsg_gen *g, uint32_t t0_elems, uint32_t t1_elems, uint32_t bits_bytes, uint32_t carry_elems) {
	if(t0_elems) {
		g->t0 = aligned_alloc(16, ((size_t)t0_elems * 2 + 15) & ~15ull);
	}
	if(t1_elems) {
		g->t1 = aligned_alloc(16, ((size_t)t1_elems * 2 + 15) & ~15ull);
	}
	if(bits_bytes) {
		g->bits = malloc(bits_bytes);
	}
	if(carry_elems) {
		g->carry = aligned_alloc(16, ((size_t)carry_elems * 2 + 15) & ~15ull);
		g->c_cap = carry_elems;
	}
	if((t0_elems && !g->t0) || (t1_elems && !g->t1) || (bits_bytes && !g->bits) || (carry_elems && !g->carry)) {
		vsg_gen_free(g);
		return -1;
	}
	return 0;
}

// ------------------------------------------------------------------ setups

int vsg_gen_setup_cw(struct vsg_gen *g, uint32_t dphase, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_CW, level_q15);
	g->nco.phase = 0;
	g->nco.dphase = dphase;
	return 0;
}

int vsg_gen_setup_am(struct vsg_gen *g, enum vsg_shape shape, uint32_t rate_dphase, int16_t depth_q14, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_AM, level_q15);
	g->shape_lut = malloc(2048 * sizeof(int16_t));
	// t0 = shape chunk (real), t1 = constant carrier chunk (complex)
	if(!g->shape_lut || vsg_gen_scratch(g, VSG_GEN_CHUNK, 2 * VSG_GEN_CHUNK, 0, 0)) {
		vsg_gen_free(g);
		return -1;
	}
	vsg_shape_lut_build(shape, g->shape_lut);
	g->osc.phase = 0;
	g->osc.dphase = rate_dphase;
	g->k_dev = (uint32_t)(uint16_t)depth_q14;
	for(uint32_t i = 0; i < VSG_GEN_CHUNK; i++) {
		g->t1[2 * i] = level_q15;
		g->t1[2 * i + 1] = 0;
	}
	return 0;
}

int vsg_gen_setup_fm(struct vsg_gen *g, enum vsg_shape shape, uint32_t rate_dphase, uint32_t k_dev, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_FM, level_q15);
	g->shape_lut = malloc(2048 * sizeof(int16_t));
	if(!g->shape_lut || vsg_gen_scratch(g, VSG_GEN_CHUNK, 0, 0, 0)) {
		vsg_gen_free(g);
		return -1;
	}
	vsg_shape_lut_build(shape, g->shape_lut);
	g->osc.phase = 0;
	g->osc.dphase = rate_dphase;
	g->k_dev = k_dev;
	return 0;
}

int vsg_gen_setup_pulse(struct vsg_gen *g, uint32_t width_samples, uint32_t period_samples, int16_t level_q15) {
	if(width_samples > period_samples || period_samples == 0) {
		return -1;
	}
	vsg_gen_common(g, VSG_GEN_PULSE, level_q15);
	g->p_width = width_samples;
	g->p_period = period_samples;
	return 0;
}

int vsg_gen_setup_multitone(struct vsg_gen *g, uint32_t nfft, uint32_t ntones, uint32_t spacing_bins, int newman, uint32_t seed, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_MULTITONE, level_q15);
	g->ring = malloc((size_t)nfft * 4);
	if(!g->ring) {
		return -1;
	}
	g->ring_owned = 1;
	double papr;
	if(vsg_multitone_build(nfft, ntones, spacing_bins, newman, seed, 0, 0, g->ring, &papr)) {
		vsg_gen_free(g);
		return -1;
	}
	if(level_q15 != 32767) {
		vsg_vscale(g->ring, g->ring, 2 * nfft, level_q15);
	}
	g->ring_len = nfft;
	return 0;
}

int vsg_gen_setup_ramp_sweep(struct vsg_gen *g, double span_hz, double sweep_s, double fs, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_RAMP_SWEEP, level_q15);
	vsg_ramp_sweep_calc(span_hz, sweep_s, fs, &g->sw_dphase0, &g->sw_dd);
	g->sw_period = (uint32_t)llrint(sweep_s * fs);
	if(g->sw_period == 0 || g->sw_dd == 0) {
		return -1;
	}
	g->nco.phase = 0;
	g->nco.dphase = g->sw_dphase0;
	return 0;
}

int vsg_gen_setup_awgn(struct vsg_gen *g, uint32_t pool_len, double bw_frac, uint32_t seed, int16_t gain_q15) {
	vsg_gen_common(g, VSG_GEN_AWGN, gain_q15);
	g->ring = malloc((size_t)pool_len * 4);
	if(!g->ring) {
		return -1;
	}
	g->ring_owned = 1;
	if(vsg_gauss_pool_build(g->ring, pool_len, bw_frac, seed)) {
		vsg_gen_free(g);
		return -1;
	}
	g->ring_len = pool_len;
	vsg_noise_init(&g->noise, g->ring, pool_len, seed + 1);
	g->seed0 = seed;
	return 0;
}

int vsg_gen_setup_digmod(struct vsg_gen *g, const struct vsg_modtable *mt, enum vsg_pulse pulse, double pulse_param, uint32_t span,
			 uint32_t L, uint32_t oq_stagger, uint32_t pn_order, uint32_t seed) {
	vsg_gen_common(g, VSG_GEN_DIGMOD, 32767);
	g->mt = *mt;
	g->L = L;
	float proto[16 * 64];
	if(vsg_firdes(pulse, L, span, pulse_param, proto)) {
		return -1;
	}
	if(vsg_firinterp_init(&g->fir, proto, L, span, oq_stagger, VSG_GEN_CHUNK)) {
		return -1;
	}
	// t0 = symbol chunk, carry = one rendered chunk of output
	if(vsg_gen_scratch(g, 2 * VSG_GEN_CHUNK, 0, VSG_GEN_CHUNK, 2 * VSG_GEN_CHUNK * L)) {
		vsg_firinterp_free(&g->fir);
		return -1;
	}
	vsg_lfsr_init(&g->pn, pn_order, 0, seed);
	g->seed0 = seed;
	g->pn_order0 = pn_order;
	return 0;
}

int vsg_gen_setup_fsk(struct vsg_gen *g, uint32_t bps, uint32_t h_milli, uint32_t L, enum vsg_pulse pulse, double pulse_param, uint32_t span,
		      uint32_t pn_order, uint32_t seed, int16_t level_q15) {
	if(bps < 1 || bps > 4) {
		return -1;
	}
	vsg_gen_common(g, VSG_GEN_FSK, level_q15);
	g->L = L;
	g->fsk_m = 1u << bps;
	g->mt.bps = bps;	// reuse bps field for bit consumption
	float proto[16 * 64];
	if(vsg_firdes(pulse, L, span, pulse_param, proto)) {
		return -1;
	}
	if(vsg_firinterp_init(&g->fir, proto, L, span, 0, VSG_GEN_CHUNK)) {
		return -1;
	}
	// NRZ levels +-16384 (half scale); k_dev = phase step at full-scale freq input, so peak
	// deviation h*Rs/2 at level 16384 -> k_dev = h/L * 2^32
	for(uint32_t k = 0; k < g->fsk_m; k++) {
		g->fsk_levels[k] = (int16_t)lrint(16384.0 * (2.0 * (double)k - (double)(g->fsk_m - 1)) / (double)(g->fsk_m - 1));
	}
	g->k_dev = (uint32_t)llrint((double)h_milli / 1000.0 / (double)L * 4294967296.0);
	// t0 = symbol impulse chunk (real), t1 = filtered freq chunk (real, chunk*L)
	if(vsg_gen_scratch(g, VSG_GEN_CHUNK, VSG_GEN_CHUNK * L, VSG_GEN_CHUNK / 2 + 8, 2 * VSG_GEN_CHUNK * L)) {
		vsg_firinterp_free(&g->fir);
		return -1;
	}
	vsg_lfsr_init(&g->pn, pn_order, 0, seed);
	g->seed0 = seed;
	g->pn_order0 = pn_order;
	return 0;
}

int vsg_gen_setup_ofdm(struct vsg_gen *g, uint32_t log2nfft, uint32_t cp_len, uint32_t win_len, uint32_t nsc, uint32_t qam_bps,
		       uint32_t pilot_every, uint32_t seed, int16_t level_q15) {
	vsg_gen_common(g, VSG_GEN_OFDM, level_q15);
	g->nfft = 1u << log2nfft;
	if(nsc >= g->nfft - 2 || nsc < 2) {
		return -1;
	}
	if(vsg_const_build(&g->mt, (qam_bps == 1 || qam_bps == 2) ? VSG_CONST_PSK : VSG_CONST_QAM, qam_bps, 23170)) {
		return -1;
	}
	if(vsg_fft_init(&g->ifft, log2nfft, 1)) {
		return -1;
	}
	if(vsg_ofdm_asm_init(&g->oasm, g->nfft, cp_len, win_len, 0)) {
		vsg_fft_free(&g->ifft);
		return -1;
	}
	g->grid = aligned_alloc(16, (size_t)g->nfft * 4);
	g->sc_pay = malloc((size_t)nsc * sizeof(int16_t));
	g->sc_pil = malloc((size_t)nsc * sizeof(int16_t));
	// carry holds one assembled symbol (cp + nfft complex, + win flush margin); elems = int16 count
	if(vsg_gen_scratch(g, 0, 0, 0, 2 * (cp_len + g->nfft + win_len))) {
		g->c_cap = 0;
	}
	if(!g->grid || !g->sc_pay || !g->sc_pil || !g->carry) {
		vsg_gen_free(g);
		return -1;
	}
	// payload subcarriers centered on DC, skipping bin 0; pilots every pilot_every-th slot
	uint32_t npay = 0;
	uint32_t npil = 0;
	uint32_t slot = 0;
	for(uint32_t i = 0; i < nsc; i++) {
		int32_t k = (int32_t)i - (int32_t)nsc / 2;
		if(k >= 0) {
			k++;	// skip DC
		}
		if(pilot_every && (slot % pilot_every) == pilot_every - 1) {
			g->sc_pil[npil++] = (int16_t)k;
		} else {
			g->sc_pay[npay++] = (int16_t)k;
		}
		slot++;
	}
	vsg_lfsr_init(&g->pn, 15, 0, seed);
	g->seed0 = seed;
	g->pn_order0 = 15;
	static const int16_t pilot_iq[2] = { 23170, 0 };
	g->ores[0].enabled = 1;
	g->ores[0].sym0 = 0;
	g->ores[0].sym1 = 0;
	g->ores[0].sc = g->sc_pay;
	g->ores[0].nsc = npay;
	g->ores[0].is_iq = 0;
	g->ores[0].mt = &g->mt;
	g->ores[0].pn = &g->pn;
	g->ores[0].scalar_q15 = level_q15;
	g->nres = 1;
	if(npil) {
		g->ores[1].enabled = 1;
		g->ores[1].sym0 = 0;
		g->ores[1].sym1 = 0;
		g->ores[1].sc = g->sc_pil;
		g->ores[1].nsc = npil;
		g->ores[1].is_iq = 1;
		g->ores[1].iq = pilot_iq;
		g->ores[1].niq = 1;
		g->ores[1].scalar_q15 = level_q15;
		g->nres = 2;
	}
	g->guard = 0;	// occupancy already defined by the subcarrier lists
	return 0;
}

int vsg_gen_setup_arb(struct vsg_gen *g, const int16_t *buf, uint32_t len) {
	if(!buf || len == 0) {
		return -1;
	}
	vsg_gen_common(g, VSG_GEN_ARB, 32767);
	g->ring = (int16_t *)(uintptr_t)buf;
	g->ring_len = len;
	g->ring_owned = 0;
	return 0;
}

// BLE beacon: the packet waveform is static per config, so the whole K-S8 -> GFSK chain runs
// once here into an owned burst buffer; run() then plays burst + true-zero gap (like PULSE with
// a sampled pulse). Fractional samples/symbol go through K-R10 after an integer-sps render.
int vsg_gen_setup_ble(struct vsg_gen *g, double fs, uint32_t channel_index, const char *name, uint32_t interval_ms, int16_t level_q15) {
	if(!name || fs < 2e6 || interval_ms == 0) {
		return -1;
	}
	vsg_gen_common(g, VSG_GEN_BLE, level_q15);

	// ADV_NONCONN_IND PDU: header (type 2, TxAdd = 1) | AdvA | Flags AD (0x06: LE General
	// Discoverable + BR/EDR not supported) | Complete Local Name AD
	uint32_t nlen = (uint32_t)strlen(name);
	if(nlen > VSG_BLE_NAME_MAX) {
		nlen = VSG_BLE_NAME_MAX;
	}
	uint8_t pdu[2 + 37];
	pdu[0] = 0x42;
	pdu[1] = (uint8_t)(6 + 3 + 2 + nlen);
	vsg_ble_adva(name, pdu + 2);
	pdu[8] = 2;
	pdu[9] = 0x01;
	pdu[10] = 0x06;
	pdu[11] = (uint8_t)(nlen + 1);
	pdu[12] = 0x09;
	memcpy(pdu + 13, name, nlen);
	uint8_t pkt[8 + sizeof(pdu)];
	uint32_t nbits = vsg_packet_ble(pdu, 13 + nlen, VSG_BLE_ADV_AA, channel_index, VSG_BLE_CRC_INIT_ADV, pkt);

	// GFSK per the LE 1M PHY: 1 Msym/s, Gaussian BT 0.5, h 0.5 (bit 1 = +250 kHz). Direct
	// integer sps when fs is a whole Msym multiple, else render at 16 MS/s and Farrow to fs.
	uint32_t L = (uint32_t)(fs / 1e6 + 0.5);
	int direct = (L >= 2 && L <= 16 && fabs(fs - (double)L * 1e6) < 0.5);
	if(!direct) {
		L = 16;
	}
	const uint32_t span = 4;
	uint32_t nsym = nbits + span;	// span trailing center-frequency symbols flush the Gaussian FIR
	float proto[16 * 64];
	if(vsg_firdes(VSG_PULSE_GAUSSIAN, L, span, 0.5, proto)) {
		return -1;
	}
	struct vsg_firinterp fir;
	if(vsg_firinterp_init(&fir, proto, L, span, 0, nsym)) {
		return -1;
	}
	int16_t *lv = malloc((size_t)nsym * 2);
	int16_t *fr = malloc((size_t)nsym * L * 2);
	int16_t *burst = malloc((size_t)nsym * L * 4);
	if(!lv || !fr || !burst) {
		vsg_firinterp_free(&fir);
		free(lv);
		free(fr);
		free(burst);
		return -1;
	}
	for(uint32_t i = 0; i < nsym; i++) {
		lv[i] = (i < nbits) ? (((pkt[i >> 3] >> (i & 7)) & 1) ? 16384 : -16384) : 0;
	}
	vsg_firinterp_rr(&fir, lv, nsym, fr);
	struct vsg_pm pm = { .phase = 0 };
	// NRZ level 16384 = half scale, so k_dev = h/L * 2^32 puts the peak deviation at h/2 * Rs
	vsg_pm_exp(&pm, fr, burst, nsym * L, (uint32_t)llrint(0.5 / (double)L * 4294967296.0), level_q15);
	vsg_firinterp_free(&fir);
	free(lv);
	free(fr);

	if(direct) {
		g->ring = burst;
		g->ring_len = nsym * L;
	} else {
		uint64_t ratio = (uint64_t)llrint((double)L * 1e6 / fs * 4294967296.0);
		uint32_t cap = (uint32_t)((double)(nsym * L) * fs / ((double)L * 1e6)) + 16;
		int16_t *rs = malloc((size_t)cap * 4);
		if(!rs) {
			free(burst);
			return -1;
		}
		struct vsg_farrow fw;
		vsg_farrow_init(&fw);
		uint32_t got = vsg_resamp_farrow(&fw, burst, nsym * L, rs, cap, ratio);
		free(burst);
		if(!got) {
			free(rs);
			return -1;
		}
		g->ring = rs;
		g->ring_len = got;
	}
	g->ring_owned = 1;
	uint64_t period = (uint64_t)llrint((double)interval_ms * 1e-3 * fs);
	if(period <= g->ring_len || period > 0xFFFFFFFFull) {
		vsg_gen_free(g);
		return -1;
	}
	g->p_period = (uint32_t)period;
	return 0;
}

// ------------------------------------------------------------------ run

static void vsg_gen_ring_copy(struct vsg_gen *g, int16_t *dst, uint32_t n) {
	while(n) {
		uint32_t take = g->ring_len - g->ring_pos;
		if(take > n) {
			take = n;
		}
		memcpy(dst, g->ring + (size_t)g->ring_pos * 2, (size_t)take * 4);
		g->ring_pos += take;
		if(g->ring_pos == g->ring_len) {
			g->ring_pos = 0;
		}
		dst += (size_t)take * 2;
		n -= take;
	}
}

// render one chunk of a block-unit mode into the carry buffer
static void vsg_gen_render_unit(struct vsg_gen *g) {
	if(g->mode == VSG_GEN_DIGMOD) {
		uint32_t nsym = g->chunk;
		uint32_t nbytes = (nsym * g->mt.bps + 7) / 8;
		uint8_t bits[VSG_GEN_CHUNK + 8];
		vsg_pn_gen(&g->pn, bits, nsym * g->mt.bps);
		(void)nbytes;
		vsg_map_bits(&g->mt, bits, 0, nsym, &g->ms, g->t0);
		vsg_firinterp_cc(&g->fir, g->t0, nsym, g->carry);
		g->c_len = nsym * g->L;
		g->c_pos = 0;
	} else if(g->mode == VSG_GEN_FSK) {
		uint32_t nsym = g->chunk;
		vsg_pn_gen(&g->pn, g->bits, nsym * g->mt.bps);
		uint32_t mask = g->fsk_m - 1;
		for(uint32_t s = 0; s < nsym; s++) {
			uint32_t idx = 0;
			for(uint32_t j = 0; j < g->mt.bps; j++) {
				uint32_t bit = (uint32_t)s * g->mt.bps + j;
				idx |= (uint32_t)((g->bits[bit >> 3] >> (bit & 7)) & 1) << j;
			}
			g->t0[s] = g->fsk_levels[idx & mask];
		}
		vsg_firinterp_rr(&g->fir, g->t0, nsym, g->t1);
		vsg_pm_exp(&g->pm, g->t1, g->carry, nsym * g->L, g->k_dev, g->level_q15);
		g->c_len = nsym * g->L;
		g->c_pos = 0;
	} else {	// OFDM
		vsg_ofdm_grid_fill(g->grid, 1, g->nfft, 0, 0, 1, g->ores, g->nres);
		int be;
		vsg_fft_run(&g->ifft, g->grid, &be);
		if(!g->norm_set) {
			g->oasm.norm_exp = be;	// first symbol defines the reference exponent
			g->norm_set = 1;
		}
		g->c_len = vsg_ofdm_asm_symbol(&g->oasm, g->grid, be, g->carry);
		g->c_pos = 0;
	}
}

void vsg_gen_run(struct vsg_gen *g, int16_t *dst, uint32_t n) {
	switch(g->mode) {
	case VSG_GEN_CW:
		vsg_nco_gen(&g->nco, NULL, dst, n, 0, g->level_q15);
		return;
	case VSG_GEN_AM: {
		uint32_t done = 0;
		while(done < n) {
			uint32_t take = n - done;
			if(take > g->chunk) {
				take = g->chunk;
			}
			vsg_shape_osc(&g->osc, g->shape_lut, g->t0, take);
			vsg_env_am(g->t1, g->t0, 16384, (int16_t)g->k_dev, dst + 2 * done, take);
			done += take;
		}
		return;
	}
	case VSG_GEN_FM: {
		uint32_t done = 0;
		while(done < n) {
			uint32_t take = n - done;
			if(take > g->chunk) {
				take = g->chunk;
			}
			vsg_shape_osc(&g->osc, g->shape_lut, g->t0, take);
			vsg_pm_exp(&g->pm, g->t0, dst + 2 * done, take, g->k_dev, g->level_q15);
			done += take;
		}
		return;
	}
	case VSG_GEN_PULSE: {
		uint32_t done = 0;
		while(done < n) {
			uint32_t take;
			if(g->p_pos < g->p_width) {
				take = g->p_width - g->p_pos;
				if(take > n - done) {
					take = n - done;
				}
				for(uint32_t i = 0; i < take; i++) {
					dst[2 * (done + i)] = g->level_q15;
					dst[2 * (done + i) + 1] = 0;
				}
			} else {
				take = g->p_period - g->p_pos;
				if(take > n - done) {
					take = n - done;
				}
				vsg_vfill_zero(dst + 2 * done, 2 * take);
			}
			g->p_pos += take;
			if(g->p_pos == g->p_period) {
				g->p_pos = 0;
			}
			done += take;
		}
		return;
	}
	case VSG_GEN_MULTITONE:
	case VSG_GEN_ARB:
		vsg_gen_ring_copy(g, dst, n);
		return;
	case VSG_GEN_BLE: {
		// packet burst + true-zero advertising gap (PULSE pattern with a sampled burst)
		uint32_t done = 0;
		while(done < n) {
			uint32_t take;
			if(g->p_pos < g->ring_len) {
				take = g->ring_len - g->p_pos;
				if(take > n - done) {
					take = n - done;
				}
				memcpy(dst + (size_t)done * 2, g->ring + (size_t)g->p_pos * 2, (size_t)take * 4);
			} else {
				take = g->p_period - g->p_pos;
				if(take > n - done) {
					take = n - done;
				}
				vsg_vfill_zero(dst + (size_t)done * 2, 2 * take);
			}
			g->p_pos += take;
			if(g->p_pos == g->p_period) {
				g->p_pos = 0;
			}
			done += take;
		}
		return;
	}
	case VSG_GEN_RAMP_SWEEP: {
		uint32_t done = 0;
		while(done < n) {
			if(g->sw_pos == 0) {
				g->nco.dphase = g->sw_dphase0;	// sawtooth flyback (phase stays continuous)
			}
			uint32_t take = g->sw_period - g->sw_pos;
			if(take > n - done) {
				take = n - done;
			}
			vsg_nco_gen(&g->nco, NULL, dst + 2 * done, take, g->sw_dd, g->level_q15);
			g->sw_pos += take;
			if(g->sw_pos == g->sw_period) {
				g->sw_pos = 0;
			}
			done += take;
		}
		return;
	}
	case VSG_GEN_AWGN:
		vsg_noise_add(&g->noise, NULL, dst, n, g->level_q15);
		return;
	default:
		break;
	}

	// block-unit modes drain through the carry buffer
	while(n) {
		if(g->c_pos == g->c_len) {
			vsg_gen_render_unit(g);
		}
		uint32_t take = g->c_len - g->c_pos;
		if(take > n) {
			take = n;
		}
		memcpy(dst, g->carry + (size_t)g->c_pos * 2, (size_t)take * 4);
		g->c_pos += take;
		dst += (size_t)take * 2;
		n -= take;
	}
}

void vsg_gen_free(struct vsg_gen *g) {
	free(g->t0);
	free(g->t1);
	free(g->bits);
	free(g->carry);
	free(g->shape_lut);
	if(g->ring_owned) {
		free(g->ring);
	}
	if(g->fir.taps) {
		vsg_firinterp_free(&g->fir);
	}
	if(g->ifft.tw) {
		vsg_fft_free(&g->ifft);
	}
	if(g->oasm.win || g->oasm.nfft) {
		vsg_ofdm_asm_free(&g->oasm);
	}
	free(g->grid);
	free(g->sc_pay);
	free(g->sc_pil);
	memset(g, 0, sizeof(*g));
}

// ------------------------------------------------------------------ deterministic reset

void vsg_gen_reset(struct vsg_gen *g) {
	g->nco.phase = 0;
	g->osc.phase = 0;
	g->pm.phase = 0;
	g->ms.prev = 0;
	g->p_pos = 0;
	g->sw_pos = 0;
	g->ring_pos = 0;
	g->c_len = 0;
	g->c_pos = 0;
	if(g->mode == VSG_GEN_RAMP_SWEEP) {
		g->nco.dphase = g->sw_dphase0;
	}
	if(g->mode == VSG_GEN_DIGMOD || g->mode == VSG_GEN_FSK || g->mode == VSG_GEN_OFDM) {
		vsg_lfsr_init(&g->pn, g->pn_order0, 0, g->seed0);
	}
	if(g->fir.taps) {
		vsg_firinterp_reset(&g->fir);
	}
	if(g->mode == VSG_GEN_OFDM) {
		g->oasm.have_tail = 0;
		g->norm_set = 0;
	}
	if(g->mode == VSG_GEN_AWGN) {
		vsg_noise_init(&g->noise, g->ring, g->ring_len, g->seed0 + 1);
	}
}

// ------------------------------------------------------------------ seamless ring planning

// N in [min_n, max_n] minimizing |signed((N * d) mod 2^32)| via continued-fraction convergents
// of d / 2^32 (denominators are the classic best-approximation ring lengths).
static uint32_t vsg_best_ring_n(uint32_t d, uint32_t min_n, uint32_t max_n, int64_t *res_out) {
	uint32_t best_n = max_n;
	int64_t best_r = (int64_t)(int32_t)(uint32_t)((uint64_t)max_n * d);
	if(best_r < 0) {
		best_r = -best_r;
	}
	uint64_t a = d;
	uint64_t b = 4294967296ull;
	uint64_t q_prev = 0;
	uint64_t q_cur = 1;
	// walk the continued fraction of d/2^32; q_cur runs through convergent denominators
	for(int it = 0; it < 64 && a; it++) {
		uint64_t k = b / a;
		uint64_t q_next = k * q_cur + q_prev;
		uint64_t r = b % a;
		b = a;
		a = r;
		q_prev = q_cur;
		q_cur = q_next;
		if(q_cur > max_n) {
			break;
		}
		uint64_t m = 1;
		if(q_cur < min_n) {
			m = (min_n + q_cur - 1) / q_cur;
		}
		uint64_t n = m * q_cur;
		if(n > max_n) {
			continue;
		}
		int64_t res = (int64_t)(int32_t)(uint32_t)((uint64_t)n * d);
		int64_t ares = res < 0 ? -res : res;
		if(ares < best_r) {
			best_r = ares;
			best_n = (uint32_t)n;
		}
	}
	if(res_out) {
		*res_out = best_r;
	}
	return best_n;
}

// render nsamp samples into a small scratch, discarding output (state advance only)
static void vsg_gen_burn(struct vsg_gen *g, uint64_t nsamp) {
	int16_t scratch[8192];
	while(nsamp) {
		uint32_t take = nsamp > 4096 ? 4096 : (uint32_t)nsamp;
		vsg_gen_run(g, scratch, take);
		nsamp -= take;
	}
}

// signed PM-phase drift across one period of nsamp samples, measured in steady state (the first
// period is burned so FIR transients don't pollute the measurement)
static int64_t vsg_pm_drift(struct vsg_gen *g, uint64_t nsamp) {
	vsg_gen_reset(g);
	vsg_gen_burn(g, nsamp);
	uint32_t p0 = g->pm.phase;
	vsg_gen_burn(g, nsamp);
	return (int64_t)(int32_t)(g->pm.phase - p0);
}

// choose C <= max_periods minimizing |signed(C * drift)| (drift small, no wrap in practice)
static uint32_t vsg_best_period_count(int64_t drift, uint32_t max_periods, int64_t *res_out) {
	if(max_periods < 1) {
		max_periods = 1;
	}
	uint32_t best_c = 1;
	int64_t best = drift < 0 ? -drift : drift;
	for(uint32_t c = 2; c <= max_periods && c <= 4096; c++) {
		int64_t r = (int64_t)(int32_t)(uint32_t)((uint64_t)c * (uint64_t)(uint32_t)drift);
		int64_t ar = r < 0 ? -r : r;
		if(ar < best) {
			best = ar;
			best_c = c;
		}
	}
	if(res_out) {
		*res_out = best;
	}
	return best_c;
}

// FSK per-period PM drift, computed analytically from the filtered frequency sequence (the
// carry buffering in the block-unit renderer means g->pm.phase leads the delivered stream, so
// render-and-diff measurement is unit-quantized garbage there). Replicates the exact chain:
// PN bits -> NRZ levels -> K-R5 rr (warmed with one full period so the FIR is in steady state)
// -> K-R4 step sum ((freq * k_dev) >> 15, int32 wrap). Leaves the generator reset.
static int16_t *vsg_fsk_freqseq(struct vsg_gen *g, uint64_t ssym) {
	uint64_t nbits = ssym * g->mt.bps;
	uint64_t nfr = ssym * g->L;
	uint8_t *bb = malloc((size_t)(nbits + 7) / 8 + 8);
	int16_t *lv = malloc((size_t)ssym * 2);
	int16_t *fr = malloc((size_t)nfr * 2);
	if(!bb || !lv || !fr) {
		free(bb);
		free(lv);
		free(fr);
		return NULL;
	}
	vsg_gen_reset(g);
	vsg_pn_gen(&g->pn, bb, (uint32_t)nbits);
	uint32_t mask = g->fsk_m - 1;
	for(uint64_t s = 0; s < ssym; s++) {
		uint32_t idx = 0;
		for(uint32_t j = 0; j < g->mt.bps; j++) {
			uint64_t bit = s * g->mt.bps + j;
			idx |= (uint32_t)((bb[bit >> 3] >> (bit & 7)) & 1) << j;
		}
		lv[s] = g->fsk_levels[idx & mask];
	}
	// two passes: the first warms the FIR so the second is the steady-state periodic sequence
	vsg_firinterp_reset(&g->fir);
	for(int pass = 0; pass < 2; pass++) {
		for(uint64_t off = 0; off < ssym; off += VSG_GEN_CHUNK) {
			uint32_t take = (uint32_t)(ssym - off > VSG_GEN_CHUNK ? VSG_GEN_CHUNK : ssym - off);
			vsg_firinterp_rr(&g->fir, lv + off, take, fr + (pass ? off * g->L : 0));
		}
	}
	free(bb);
	free(lv);
	vsg_gen_reset(g);
	return fr;
}

// exact K-R4 per-period phase advance for a given k_dev: sum of ((freq * k_dev) >> 15), int32 wrap
static int64_t vsg_fsk_drift_of(const int16_t *fr, uint64_t nfr, uint32_t k_dev) {
	uint32_t sum = 0;
	for(uint64_t i = 0; i < nfr; i++) {
		sum += (uint32_t)(int32_t)(((int64_t)fr[i] * (int64_t)k_dev) >> 15);
	}
	return (int64_t)(int32_t)sum;
}

// nudge k_dev (<= 0.1%) so the per-period PM drift approaches zero; returns the residual drift
static int64_t vsg_tune_k_dev(struct vsg_gen *g, uint64_t period) {
	int64_t d1 = vsg_pm_drift(g, period);
	if(d1 == 0) {
		return 0;
	}
	uint32_t kd0 = g->k_dev;
	uint32_t step = kd0 / 4096 ? kd0 / 4096 : 1;
	g->k_dev = kd0 + step;
	int64_t d2 = vsg_pm_drift(g, period);
	int64_t slope_num = d2 - d1;
	g->k_dev = kd0;
	if(slope_num == 0) {
		return d1;
	}
	int64_t corr = -(d1 * (int64_t)step) / slope_num;
	int64_t max_corr = (int64_t)kd0 / 1024 ? (int64_t)kd0 / 1024 : 1;
	if(corr > max_corr) {
		corr = max_corr;
	}
	if(corr < -max_corr) {
		corr = -max_corr;
	}
	g->k_dev = (uint32_t)((int64_t)kd0 + corr);
	int64_t d3 = vsg_pm_drift(g, period);
	if((d3 < 0 ? -d3 : d3) >= (d1 < 0 ? -d1 : d1)) {
		g->k_dev = kd0;	// nudge didn't help (nonlinear rounding regime): keep exact deviation
		return d1;
	}
	return d3;
}

static uint64_t vsg_gcd64(uint64_t a, uint64_t b) {
	while(b) {
		uint64_t t = a % b;
		a = b;
		b = t;
	}
	return a;
}

int vsg_gen_ring_spec(struct vsg_gen *g, double fs, uint32_t max_samples, struct vsg_ring_spec *rs) {
	rs->warmup = 0;
	rs->len = 0;
	rs->period = 0;
	rs->exact = 0;
	rs->seam_cycles = 0.0;
	(void)fs;

	switch(g->mode) {
	case VSG_GEN_CW: {
		if(g->nco.dphase == 0) {
			rs->len = 4096;
			rs->exact = 1;
		} else {
			int64_t res;
			rs->len = vsg_best_ring_n(g->nco.dphase, 4096, max_samples, &res);
			rs->exact = (res == 0);
			rs->seam_cycles = (double)res / 4294967296.0;
		}
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_AM: {
		int64_t res;
		rs->len = vsg_best_ring_n(g->osc.dphase, 4096, max_samples, &res);
		rs->exact = (res == 0);
		rs->seam_cycles = (double)res / 4294967296.0;	// shape-osc cycles, env-only seam
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_FM: {
		// one shape cycle (continued-fraction pick); PM phase closed by the period-count search,
		// with the k_dev nudge as a fallback when the search alone can't close the seam
		int64_t osc_res;
		uint32_t nc = vsg_best_ring_n(g->osc.dphase, 256, max_samples, &osc_res);
		int64_t drift = vsg_pm_drift(g, nc);
		int64_t res;
		uint32_t cnum = vsg_best_period_count(drift, max_samples / (nc ? nc : 1), &res);
		if(res > (1 << 15)) {
			drift = vsg_tune_k_dev(g, nc);
			cnum = vsg_best_period_count(drift, max_samples / (nc ? nc : 1), &res);
		}
		rs->len = cnum * nc;
		rs->exact = (res == 0 && osc_res == 0);
		rs->seam_cycles = (double)res / 4294967296.0;
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_PULSE: {
		if(g->p_period > max_samples) {
			rs->len = max_samples;
			rs->exact = 0;
			rs->seam_cycles = 1.0;	// truncated period: hard seam
		} else {
			uint32_t k = max_samples / g->p_period;
			uint32_t kmin = (4096 + g->p_period - 1) / g->p_period;
			if(k > kmin) {
				k = kmin;	// smallest ring >= 4096 samples: DDR-friendly, still exact
			}
			rs->len = k * g->p_period;
			rs->exact = 1;
		}
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_RAMP_SWEEP: {
		// NCO phase advance over one period is analytic: N*d0 + dd*N*(N-1)/2 (mod 2^32)
		uint64_t n = g->sw_period;
		uint32_t adv = (uint32_t)((uint64_t)g->sw_dphase0 * n + (uint64_t)(int64_t)g->sw_dd * ((n * (n - 1)) / 2));
		int64_t res;
		uint32_t cnum = vsg_best_period_count((int64_t)(int32_t)adv, max_samples / (g->sw_period ? g->sw_period : 1), &res);
		if((uint64_t)cnum * g->sw_period > max_samples) {
			cnum = max_samples / g->sw_period ? max_samples / g->sw_period : 1;
		}
		rs->len = cnum * g->sw_period;
		if(rs->len > max_samples) {
			rs->len = max_samples;
		}
		rs->exact = 0;	// the retrace is a by-design discontinuity; phase residue is secondary
		rs->seam_cycles = (double)res / 4294967296.0;
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_MULTITONE:
	case VSG_GEN_ARB: {
		rs->len = g->ring_len;
		rs->exact = (g->mode == VSG_GEN_MULTITONE);
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_BLE: {
		// the packet repeats verbatim every interval: ring = burst, gap = K-R9 zero pad —
		// bit-exact by construction and independent of the interval length
		rs->len = g->ring_len;
		rs->period = g->p_period;
		rs->exact = 1;
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_AWGN: {
		rs->len = 0;	// live: play the pool through K-R8 in the pump, infinite/non-repeating
		rs->exact = 1;
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_DIGMOD: {
		uint64_t p = (1ull << g->pn_order0) - 1;	// PN bit period
		uint64_t bps = g->mt.bps;
		uint64_t ssym = p / vsg_gcd64(bps, p);		// symbol-sequence period
		uint64_t krep = 1;
		uint32_t delta = 0;
		if(g->mt.diff_add) {
			// fold the differential index accumulation: output repeats after krep periods
			vsg_gen_reset(g);
			uint64_t nbits = ssym * bps;
			uint8_t *bb = malloc((size_t)(nbits + 7) / 8 + 8);
			if(!bb) {
				return -1;
			}
			vsg_pn_gen(&g->pn, bb, (uint32_t)nbits);
			uint32_t mask = g->mt.npoints - 1;
			uint64_t acc = 0;
			for(uint64_t sym = 0; sym < ssym; sym++) {
				uint32_t idx = 0;
				for(uint32_t j = 0; j < bps; j++) {
					uint64_t bit = sym * bps + j;
					idx |= (uint32_t)((bb[bit >> 3] >> (bit & 7)) & 1) << j;
				}
				acc += idx;
			}
			free(bb);
			delta = (uint32_t)(acc & mask);
			krep = delta ? (uint64_t)g->mt.npoints / vsg_gcd64(delta, g->mt.npoints) : 1;
		}
		uint64_t total = ssym * krep * g->L;
		if(total > max_samples) {
			rs->len = (max_samples / g->L) * g->L;	// PN too long for the cap: plain ring
			rs->warmup = 0;
			rs->exact = 0;
			rs->seam_cycles = 1.0;
			vsg_gen_reset(g);
			return 0;
		}
		rs->len = (uint32_t)total;
		rs->warmup = (uint32_t)(ssym * g->L);	// one full period primes FIR + OQPSK delay line
		rs->exact = 1;
		vsg_gen_reset(g);
		// warmup must BE the loop tail: start one period before the wrap point
		g->ms.prev = (uint32_t)(((krep - 1) * delta) & (g->mt.npoints - 1));
		return 0;
	}
	case VSG_GEN_FSK: {
		uint64_t p = (1ull << g->pn_order0) - 1;
		uint64_t bps = g->mt.bps;
		uint64_t ssym = p / vsg_gcd64(bps, p);
		uint64_t period = ssym * g->L;
		if(period * 2 > max_samples) {
			rs->len = max_samples;
			rs->exact = 0;
			rs->seam_cycles = 1.0;
			vsg_gen_reset(g);
			return 0;
		}
		// joint (C, k_dev) search: the seam residue is |C * drift(k_dev) mod 2^32|. For each
		// period count C the ideal drift is the nearest multiple of 2^32/C; if a <= 0.1% k_dev
		// nudge reaches it, evaluate the EXACT residue (integer rounding included) and keep the
		// best. The freq sequence is k_dev-independent, so candidates cost one 32k-mul sum each.
		int16_t *fr = vsg_fsk_freqseq(g, ssym);
		uint64_t nfr = ssym * g->L;
		uint32_t max_c = (uint32_t)((max_samples - period) / period);
		if(!fr) {
			return -1;
		}
		uint32_t kd0 = g->k_dev;
		int64_t d0 = vsg_fsk_drift_of(fr, nfr, kd0);
		int64_t res;
		uint32_t cnum = vsg_best_period_count(d0, max_c, &res);
		uint32_t kd_best = kd0;
		if(res > 1024) {
			// drift(kd) = d0 + (sum f / 2^15) * dkd + rounding wiggle (bounded by ~nfr/2): use the
			// analytic slope for the coarse aim (a finite-difference probe measures only the
			// wiggle), then an exact +-64-LSB scan absorbs the wiggle. Small C preferred: the
			// final seam residue scales as C * |drift - target|.
			int64_t sum_f = 0;
			for(uint64_t i = 0; i < nfr; i++) {
				sum_f += fr[i];
			}
			double slope = (double)sum_f / 32768.0;
			double max_corr = (double)(kd0 / 1024 ? kd0 / 1024 : 1);
			int tried = 0;
			for(uint32_t c = 1; c <= max_c && tried < 4 && res > 512; c++) {
				double per = 4294967296.0 / (double)c;
				double target = per * floor((double)d0 / per + 0.5);
				double t = (slope != 0.0) ? (target - (double)d0) / slope : 1e18;
				if(t > max_corr || t < -max_corr) {
					continue;
				}
				tried++;
				uint32_t kdc = (uint32_t)((double)kd0 + t);
				for(int32_t w = -256; w <= 256; w++) {
					uint32_t kd1 = kdc + (uint32_t)(int32_t)w;
					int64_t d1 = vsg_fsk_drift_of(fr, nfr, kd1);
					int64_t r1 = (int64_t)(int32_t)(uint32_t)((uint64_t)c * (uint64_t)(uint32_t)d1);
					if(r1 < 0) {
						r1 = -r1;
					}
					if(r1 < res) {
						res = r1;
						cnum = c;
						kd_best = kd1;
					}
				}
			}
		}
		free(fr);
		g->k_dev = kd_best;
		rs->len = (uint32_t)(cnum * period);
		rs->warmup = (uint32_t)period;		rs->len = (uint32_t)(cnum * period);
		rs->warmup = (uint32_t)period;
		rs->exact = (res == 0);
		rs->seam_cycles = (double)res / 4294967296.0;
		vsg_gen_reset(g);
		return 0;
	}
	case VSG_GEN_OFDM: {
		uint64_t p = 32767;
		uint64_t bsym = (uint64_t)g->ores[0].nsc * g->mt.bps;	// PN bits consumed per symbol (payload only)
		if(!bsym) {
			return -1;
		}
		uint64_t ssym = p / vsg_gcd64(bsym, p);
		uint64_t samp_per_sym = g->oasm.cp_len + g->nfft;
		uint64_t total = ssym * samp_per_sym;
		if(total + samp_per_sym > max_samples) {
			rs->len = max_samples;
			rs->exact = 0;
			rs->seam_cycles = 1.0;
			vsg_gen_reset(g);
			return 0;
		}
		rs->len = (uint32_t)total;
		rs->warmup = (uint32_t)samp_per_sym;	// last symbol of the period primes the OLA tail
		rs->exact = 1;
		vsg_gen_reset(g);
		// position PN at the last symbol of the period; after it, the LFSR wraps to the seed
		// state exactly (ssym * bsym is a multiple of the PN bit period)
		{
			uint64_t skip = ((ssym - 1) * bsym) % p;
			uint8_t burn[4096];
			while(skip) {
				uint32_t take = skip > 8 * sizeof(burn) ? 8 * (uint32_t)sizeof(burn) : (uint32_t)skip;
				vsg_pn_gen(&g->pn, burn, take);
				skip -= take;
			}
		}
		return 0;
	}
	default:
		return -1;
	}
}

// ------------------------------------------------------------------ OFDM multi-core seek

int vsg_gen_ofdm_seek(struct vsg_gen *g, uint64_t sym_index, int norm_exp) {
	if(g->mode != VSG_GEN_OFDM || sym_index == 0) {
		return -1;
	}
	vsg_gen_reset(g);
	uint64_t bsym = (uint64_t)g->ores[0].nsc * g->mt.bps;
	uint64_t p = 32767;
	uint64_t skip = ((sym_index - 1) * bsym) % p;
	uint8_t burn[4096];
	while(skip) {
		uint32_t take = skip > 8 * sizeof(burn) ? 8 * (uint32_t)sizeof(burn) : (uint32_t)skip;
		vsg_pn_gen(&g->pn, burn, take);
		skip -= take;
	}
	g->oasm.norm_exp = norm_exp;
	g->norm_set = 1;
	// render symbol sym_index-1 to prime the overlap-add tail, discard its samples
	vsg_gen_burn(g, g->oasm.cp_len + g->nfft);
	return 0;
}
