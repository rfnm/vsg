// vsg generator layer — the actual vector-signal-generator modes (spec §5), composed from the
// kernels in vsg.h. Each generator is a streaming object: configure once, then vsg_gen_run()
// produces any number of baseband cs16 samples per call, restartable at any block boundary.
// Output feeds the DDR ring -> K-R9 tx_playback -> local transport (impairments live in K-R9).
//
// Mode -> kernel chains implemented here:
//   CW           K-R1 tone (dial offset within the DAC passband)
//   AM           K-R2 shape_osc -> K-R3 env_am fast path on the carrier
//   FM           K-R2 shape_osc -> K-R4 pm_exp
//   PULSE        gated carrier (width/period counters)
//   MULTITONE    K-C3 buffer -> loop
//   RAMP SWEEP   K-R1 chirp with per-period dphase reload (sawtooth)
//   AWGN         K-C4 pool -> K-R8 (x = NULL)
//   DIGMOD       K-S1 PN -> K-S2 map (any vsg_modtable: PSK/QAM/ASK/APSK/custom, +-diff)
//                -> K-R5 firinterp_cc (RRC/rect/... , oq_stagger for OQPSK)
//   FSK          K-S1 PN -> NRZ freq impulses -> K-R5 rr (gauss/rect/halfsine) -> K-R4
//                (covers 2/4-FSK, GFSK, MSK h=0.5, GMSK via BT)
//   OFDM         K-S10 grid (payload + optional pilots) -> K-R7 ifft -> K-S11 CP/window/OLA
//   BLE          K-S8 adv packet bits -> NRZ -> K-R5 rr (gauss BT 0.5) -> K-R4 (+ K-R10 when
//                fs is not a whole Msym multiple), rendered ONCE into a burst ring; the
//                advertising-interval gap plays as true zeros (ring period pad, K-R9 semantics)
//   ARB          K-C6-loaded (or any DDR) buffer -> loop
// Step sweep is control-plane (K-C7 retune events + CW), not a sample generator.
// Not yet composed: 802.11a packet mode (needs the K-S9 assembler).

#ifndef VSG_MODES_H
#define VSG_MODES_H

#include "vsg.h"

#ifdef __cplusplus
extern "C" {
#endif

enum vsg_gen_mode {
	VSG_GEN_CW = 0,
	VSG_GEN_AM,
	VSG_GEN_FM,
	VSG_GEN_PULSE,
	VSG_GEN_MULTITONE,
	VSG_GEN_RAMP_SWEEP,
	VSG_GEN_AWGN,
	VSG_GEN_DIGMOD,
	VSG_GEN_FSK,
	VSG_GEN_OFDM,
	VSG_GEN_ARB,
	VSG_GEN_BLE,
};

struct vsg_gen {
	enum vsg_gen_mode mode;
	int16_t level_q15;
	uint32_t chunk;

	// scratch (sized at setup)
	int16_t *t0;
	int16_t *t1;
	uint8_t *bits;

	// kernel states (only the ones the mode uses are initialized)
	struct vsg_nco nco;
	struct vsg_osc osc;
	struct vsg_pm pm;
	struct vsg_lfsr pn;
	struct vsg_mapstate ms;
	struct vsg_modtable mt;
	struct vsg_firinterp fir;
	struct vsg_noise noise;
	int16_t *shape_lut;

	// loop buffer (multitone / arb / awgn pool)
	int16_t *ring;
	uint32_t ring_len;
	uint32_t ring_pos;
	int ring_owned;

	uint32_t k_dev;
	uint32_t L;
	uint32_t fsk_m;
	int16_t fsk_levels[16];

	uint32_t p_width, p_period, p_pos;
	uint32_t sw_dphase0, sw_period, sw_pos;
	int32_t sw_dd;

	// OFDM
	struct vsg_fft_plan ifft;
	struct vsg_ofdm_asm oasm;
	int16_t *grid;
	int16_t *sc_pay;
	int16_t *sc_pil;
	struct vsg_ofdm_res ores[2];
	uint32_t nres;
	uint32_t nfft, guard;
	int norm_set;

	// carry-out for block-unit modes
	int16_t *carry;
	uint32_t c_cap, c_len, c_pos;

	// setup snapshot for vsg_gen_reset (deterministic restart without re-setup)
	uint32_t seed0;
	uint32_t pn_order0;
};

// Seamless-loop planning: after setup, vsg_gen_ring_spec() picks a ring length (and a warmup
// prefix) such that looping ring[0..len) is (bit-)exactly the infinite generator stream:
// - digmod/ofdm/fsk: PN-period-aligned symbol counts (differential encoding folds its index
//   accumulation period in); FIR/OLA history at the wrap matches because the warmup prefix is
//   exactly the last period of the loop content.
// - fm/fsk: k_dev is nudged by <= 0.1% (ppm-scale deviation change, reported) so the PM phase
//   returns to its start; the residual seam is reported in carrier cycles.
// - am: ring length chosen by continued-fraction approximation of the shape-oscillator rate.
// - pulse: integer pulse periods (exact). sweep: integer sweep periods (the retrace is a
//   spectral discontinuity by design; phase residue reported). multitone/arb: inherent rings.
// - awgn: len = 0 -> "live" (play the pool through K-R8 in the pump; infinite, non-repeating).
// - ble: the ring is the packet burst only and period carries the advertising interval — play
//   with K-R9's zero-pad period semantics (vsg_txpb.period) so a 10 s interval never costs DDR.
// After the call the generator is positioned to render warmup + len samples; the caller keeps
// the last len (the warmup primes filter/OLA/delay-line state so the wrap is seam-free).
struct vsg_ring_spec {
	uint32_t warmup;	// samples to render and discard before the ring content
	uint32_t len;		// ring length in complex samples (0 = live mode, no ring)
	uint32_t period;	// loop period incl. zero pad (K-R9 pad rule); 0 = len (no pad)
	int exact;		// 1 = bit-exact loop, 0 = engineering-grade (see seam_cycles)
	double seam_cycles;	// residual phase jump at the wrap, in carrier cycles
};

int vsg_gen_ring_spec(struct vsg_gen *g, double fs, uint32_t max_samples, struct vsg_ring_spec *rs);

// Deterministic restart: rewind every kernel state to the post-setup point (same PN seed, zero
// phases, cleared FIR/OLA/carry state). Cheap; no allocation.
void vsg_gen_reset(struct vsg_gen *g);

// OFDM multi-core render support: position an identically-configured generator at symbol
// sym_index (> 0), priming the overlap-add tail by internally rendering symbol sym_index-1
// (discarded) with the given BFP normalization exponent (must come from the first generator's
// first symbol so both halves normalize identically). After this call vsg_gen_run() emits
// symbol sym_index onward, bit-exact with a single generator that rendered from the start.
int vsg_gen_ofdm_seek(struct vsg_gen *g, uint64_t sym_index, int norm_exp);

// dphase units throughout: uint32 turns per sample (round(f/fs * 2^32)), fs = the DAC stream rate.
int vsg_gen_setup_cw(struct vsg_gen *g, uint32_t dphase, int16_t level_q15);
// AM headroom is the caller's: level_q15 * (1 + depth_q14/16384) must stay within full scale.
int vsg_gen_setup_am(struct vsg_gen *g, enum vsg_shape shape, uint32_t rate_dphase, int16_t depth_q14 /* 16384 = 100% */, int16_t level_q15);
int vsg_gen_setup_fm(struct vsg_gen *g, enum vsg_shape shape, uint32_t rate_dphase, uint32_t k_dev /* peak dev, phase step */, int16_t level_q15);
int vsg_gen_setup_pulse(struct vsg_gen *g, uint32_t width_samples, uint32_t period_samples, int16_t level_q15);
int vsg_gen_setup_multitone(struct vsg_gen *g, uint32_t nfft, uint32_t ntones, uint32_t spacing_bins, int newman, uint32_t seed, int16_t level_q15);
int vsg_gen_setup_ramp_sweep(struct vsg_gen *g, double span_hz, double sweep_s, double fs, int16_t level_q15);
int vsg_gen_setup_awgn(struct vsg_gen *g, uint32_t pool_len, double bw_frac, uint32_t seed, int16_t gain_q15);
// Linear digital mod: symbol rate = fs / L. mt is copied; build it with peak_q15 = desired
// constellation peak (headroom for pulse overshoot is the caller's policy, -3 dBFS typical).
int vsg_gen_setup_digmod(struct vsg_gen *g, const struct vsg_modtable *mt, enum vsg_pulse pulse, double pulse_param, uint32_t span,
			 uint32_t L, uint32_t oq_stagger, uint32_t pn_order, uint32_t seed);
// FSK family: M = 1<<bps tones, h_milli = 1000*h (500 = MSK-class), symbol rate = fs / L.
int vsg_gen_setup_fsk(struct vsg_gen *g, uint32_t bps, uint32_t h_milli, uint32_t L, enum vsg_pulse pulse, double pulse_param, uint32_t span,
		      uint32_t pn_order, uint32_t seed, int16_t level_q15);
// Generic OFDM: nsc payload subcarriers centered on (nulled) DC, QAM bps, optional constant BPSK
// pilots every pilot_every-th payload slot, CP and RC window in samples.
int vsg_gen_setup_ofdm(struct vsg_gen *g, uint32_t log2nfft, uint32_t cp_len, uint32_t win_len, uint32_t nsc, uint32_t qam_bps,
		       uint32_t pilot_every, uint32_t seed, int16_t level_q15);
// ARB loop playback of a caller-owned DDR buffer (not copied, not freed).
int vsg_gen_setup_arb(struct vsg_gen *g, const int16_t *buf, uint32_t len);
// BLE LE 1M advertising beacon (K-S8): a legal ADV_NONCONN_IND (TxAdd = 1, AdvA from
// vsg_ble_adva(name), Flags 0x06 + Complete Local Name ADs) GFSK-modulated at 1 Msym/s,
// BT 0.5, h 0.5 (+-250 kHz), repeating every interval_ms with true-zero gaps. channel_index
// (37/38/39) keys the whitening ONLY — the carrier stays wherever the radio is tuned. name is
// capped at VSG_BLE_NAME_MAX chars. fs >= 2e6; whole-Msym fs (2..16 MS/s) renders directly at
// integer sps, anything else renders at 16 MS/s and Farrow-resamples (K-R10) to fs.
#define VSG_BLE_NAME_MAX 20
int vsg_gen_setup_ble(struct vsg_gen *g, double fs, uint32_t channel_index, const char *name, uint32_t interval_ms, int16_t level_q15);

void vsg_gen_run(struct vsg_gen *g, int16_t *dst, uint32_t n);
void vsg_gen_free(struct vsg_gen *g);

#ifdef __cplusplus
}
#endif

#endif
