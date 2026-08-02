// vsg — VSG60-class signal generation kernels for the RFNM Lime host CPU (i.MX8MP, 4x Cortex-A53).
// Spec: docs/vsg-kernel-spec.md. aarch64/NEON only — this library has no other deployment target.
// Rendered waveforms live in DDR only (loop buffers, ARB pools); nothing is ever written to eMMC.
//
// Conventions (spec §0):
// - cs16 buffers are interleaved complex int16 Q15, I then Q; a count n means n complex samples = 2n int16.
// - Phase is uint32 turns: 2^32 == 2*pi. dphase = round(f/fs * 2^32). Wraps for free.
// - FIR accumulators are int32 (Q15*Q15 = Q30), reductions int64. Rounding is round-half-up
//   (add 1 << (sh-1), arithmetic shift right), then saturate to int16 — pinned to the NEON-native
//   SQRSHRN/SQRSHL/SQRDMULH forms. The per-sample tail code inside each kernel replicates them
//   exactly, as does the reference model in tests/ref.c.
// - All kernels are streaming: explicit state in/out, restartable at any block boundary.
// - Kernels are single-stream and thread-agnostic: parallelism = independent instances/blocks on
//   different cores (target deployment uses at least two fill cores + the playback core).

#ifndef VSG_H
#define VSG_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Build the shared sin/cos LUT. Must be called once before any kernel that uses it
// (nco_gen, pm_exp, cexp_block, tx_playback).
void vsg_init(void);

// ---------------------------------------------------------------------------------------------
// K-R1 nco_gen — NCO / rotator / chirp
// src == NULL: generate pure tone (or chirp when ddphase != 0). src != NULL: rotate/mix src.
// Exact math per sample:
//   rot   = cexp(phase)                                   (LUT + lerp, +-32767, spurs < -90 dBc)
//   rotg  = sat16((rot * gain_q15 + 2^14) >> 15)
//   tone: dst = rotg
//   mix:  dst.i = sat16((src.i*rotg.i - src.q*rotg.q + 2^14) >> 15)
//         dst.q = sat16((src.i*rotg.q + src.q*rotg.i + 2^14) >> 15)
//   phase += dphase; dphase += ddphase                    (uint32 wrap, per sample, post-output)
// ---------------------------------------------------------------------------------------------
struct vsg_nco {
	uint32_t phase;
	uint32_t dphase;
};

void vsg_nco_gen(struct vsg_nco *st, const int16_t *src, int16_t *dst, uint32_t n, int32_t ddphase, int16_t gain_q15);

// cexp over a caller-provided phase array (shared back-end of K-R1/K-R4).
void vsg_cexp_block(const uint32_t *phase, int16_t *dst, uint32_t n, int16_t gain_q15);

// ---------------------------------------------------------------------------------------------
// K-R2 shape_osc — low-frequency modulation oscillator (AM/FM Shape: sine/triangle/square/ramp)
// lut is 1024 entries of (value, delta) int16 pairs (int16[2048]) built by vsg_shape_lut_build.
// out = lut_val[idx] + ((lut_delta[idx] * frac_q15 + 2^14) >> 15), idx = phase >> 22.
// ---------------------------------------------------------------------------------------------
struct vsg_osc {
	uint32_t phase;
	uint32_t dphase;
};

enum vsg_shape {
	VSG_SHAPE_SINE = 0,
	VSG_SHAPE_TRIANGLE = 1,
	VSG_SHAPE_SQUARE = 2,		// few-sample raised-cosine edges to bound spectrum
	VSG_SHAPE_RAMP = 3,
};

void vsg_shape_lut_build(enum vsg_shape shape, int16_t *lut /* int16[2048] */);
void vsg_shape_osc(struct vsg_osc *st, const int16_t *lut, int16_t *dst, uint32_t n);

// ---------------------------------------------------------------------------------------------
// K-R3 env_mul — real envelope (Q14, unity = 16384) times complex signal; product >> 14, saturate.
// env_am is the AM fast path: env[i] = sat16(offset_q14 + sat16((depth_q14 * shape[i] + 2^14) >> 15))
// fused with the multiply, so AM is a single pass (spec K-R3 note).
// ---------------------------------------------------------------------------------------------
void vsg_env_mul(const int16_t *x, const int16_t *env_q14, int16_t *dst, uint32_t n);
void vsg_env_am(const int16_t *x, const int16_t *shape_q15, int16_t offset_q14, int16_t depth_q14, int16_t *dst, uint32_t n);

// ---------------------------------------------------------------------------------------------
// K-R4 pm_exp — phase-modulation integrator + exp (FM and every FSK/GFSK/MSK back-end).
// Per sample: phase += (int32)(((int64)freq[i] * k_dev) >> 15); then LUT sin/cos (shared with K-R1).
// k_dev = round(f_dev/fs * 2^32) at full-scale input; must be <= 2^31 (f_dev < fs/2).
// ---------------------------------------------------------------------------------------------
struct vsg_pm {
	uint32_t phase;
};

void vsg_pm_exp(struct vsg_pm *st, const int16_t *freq_q15, int16_t *dst, uint32_t n, uint32_t k_dev, int16_t gain_q15);

// ---------------------------------------------------------------------------------------------
// K-C1 firdes — pulse-shaping prototype design (float, config time) for K-R5.
// Designs ntaps = L * span taps, group delay (ntaps-1)/2 outputs, DC gain normalized to L
// (so each polyphase bank has ~unity gain and symbol amplitude is preserved).
// param: RRC alpha (0..1], Gaussian BT; ignored for rect/half-sine.
// Note: half-sine spanning 2 symbols (span = 2) is the MSK/OQPSK pulse.
// ---------------------------------------------------------------------------------------------
enum vsg_pulse {
	VSG_PULSE_RRC = 0,
	VSG_PULSE_GAUSSIAN = 1,
	VSG_PULSE_RECT = 2,
	VSG_PULSE_HALFSINE = 3,
};

int vsg_firdes(enum vsg_pulse type, uint32_t L, uint32_t span, double param, float *taps /* L*span */);

// ---------------------------------------------------------------------------------------------
// K-R5 firinterp — polyphase interpolating FIR, real taps x complex (cc) or real (rr) data.
// Taps are quantized at init: common output shift maximizing precision under two guards that make
// int32 accumulation overflow-free: max |tap_q15| <= 32767 and per-bank sum |tap_q15| <= 65535.
// oq_stagger: delay the Q lane by L/2 output samples (OQPSK / half-sine MSK route).
// A given instance is either cc or rr, not both (shared history buffer).
// ---------------------------------------------------------------------------------------------
struct vsg_firinterp {
	uint32_t L;			// interpolation factor (2..16)
	uint32_t span;			// taps per phase before padding
	uint32_t ntaps_pp;		// taps per phase padded to a multiple of 4
	int32_t shift;			// common output shift
	int16_t *taps;			// [L][ntaps_pp*2] reversed + duplicated per I/Q lane (per-output tail path)
	int16_t *taps_r;		// [L][ntaps_pp] reversed (grouped NEON path + rr path)
	int16_t *hist;			// (ntaps_pp-1) complex samples carried across calls
	int16_t *work;			// scratch: history ++ input block
	uint32_t max_nsym;		// work sizing
	uint32_t oq_stagger;		// 0 or 1
	int16_t *oq_dline;		// L/2 Q-lane delay line
	uint32_t oq_pos;
};

int vsg_firinterp_init(struct vsg_firinterp *f, const float *taps, uint32_t L, uint32_t span, uint32_t oq_stagger, uint32_t max_nsym);
void vsg_firinterp_reset(struct vsg_firinterp *f);
void vsg_firinterp_free(struct vsg_firinterp *f);

void vsg_firinterp_cc(struct vsg_firinterp *f, const int16_t *syms, uint32_t nsym, int16_t *dst);	// dst: nsym*L complex
void vsg_firinterp_rr(struct vsg_firinterp *f, const int16_t *in, uint32_t n, int16_t *dst);		// dst: n*L real (FSK freq impulses)

// ---------------------------------------------------------------------------------------------
// K-S1 pn_lfsr — PN sequence generator (Fibonacci LFSR, VSG60-style seedable).
// Right-shift structure: out = state bit 0, feedback = parity(state & taps) shifted in at the top.
// For polynomial x^N + x^k + 1 the mask is (1<<k)|1; taps = 0 selects the standard polynomial for
// order 7 (x^7+x^6+1), 9 (x^9+x^5+1) or 15 (x^15+x^14+1). seed = 0 -> all ones. Bits pack LSB-first.
// ---------------------------------------------------------------------------------------------
struct vsg_lfsr {
	uint32_t state;
	uint32_t taps;
	uint32_t order;
};

void vsg_lfsr_init(struct vsg_lfsr *st, uint32_t order, uint32_t taps, uint32_t seed);
void vsg_pn_gen(struct vsg_lfsr *st, uint8_t *bits_packed, uint32_t nbits);

// ---------------------------------------------------------------------------------------------
// K-C2 const_build — constellation tables for K-S2.
// Points are normalized so the peak magnitude equals peak_q15 (headroom policy stays with the
// caller; spec convention: -3 dBFS single-carrier = 23170); rms_q15 reports the resulting RMS for
// level/SNR calculations. Label conventions (documented, replaceable via _custom):
//   PSK: gray-coded positions, phase offset pi/4 for QPSK, else 0
//   QAM: even bps = square with per-axis gray; bps 3 = 2x4 rectangle; bps 5/7 = cross, row-scan labels
//   ASK: unipolar equally spaced amplitudes 0..peak on I, natural label order
//   APSK: rings assigned label-sequentially (custom table for DVB-S2-exact mappings)
// diff_add = 1 enables differential encoding in the mapper: index = (prev + idx) mod npoints.
// ---------------------------------------------------------------------------------------------
struct vsg_modtable {
	uint32_t bps;		// bits per symbol, 1..8
	uint32_t npoints;	// 1 << bps
	uint32_t diff_add;
	int16_t rms_q15;
	int16_t iq[512];	// interleaved I,Q
};

enum vsg_const_family {
	VSG_CONST_PSK = 0,
	VSG_CONST_QAM = 1,
	VSG_CONST_ASK = 2,
};

int vsg_const_build(struct vsg_modtable *t, enum vsg_const_family fam, uint32_t bps, int16_t peak_q15);
int vsg_const_build_apsk(struct vsg_modtable *t, uint32_t nrings, const uint32_t *counts, const double *radii, const double *phase_deg, int16_t peak_q15);
int vsg_const_build_custom(struct vsg_modtable *t, uint32_t bps, const float *iq /* 2^bps (I,Q) pairs, any scale */, int16_t peak_q15);

// ---------------------------------------------------------------------------------------------
// K-S2 map_bits — packed bits -> cs16 symbols via ModTable (+ optional differential encoding).
// Bits are consumed LSB-first from the packed stream starting at bit_offset; the first consumed
// bit is the LSB of the symbol index (matches vsg_pn_gen packing).
// The packed buffer must stay readable for 8 bytes past the byte holding the last consumed bit
// (the mapper reads a 64-bit window); pad allocations accordingly.
// ---------------------------------------------------------------------------------------------
struct vsg_mapstate {
	uint32_t prev;
};

void vsg_map_bits(const struct vsg_modtable *t, const uint8_t *bits_packed, uint64_t bit_offset, uint32_t nsym, struct vsg_mapstate *st, int16_t *syms);

// ---------------------------------------------------------------------------------------------
// K-R9 tx_playback — fused real-time output pass (the only kernel with a deadline).
// One memory pass: DDR ring -> conj -> rotate*gain -> 2x2 I/Q imbalance -> +DC -> dst.
// Exact per-sample chain:
//   x = (gate_on && pos < ring_len) ? ring[pos] : 0
//   conj:      x.q = sat16(-x.q)                                   (block-level flag)
//   rotator:   K-R1 mix semantics with rotg = sat16((cexp(rot_phase)*gain_q15 + 2^14) >> 15);
//              bypassed EXACTLY (gain-only path) when rot_phase == 0 && rot_dphase == 0
//   gain-only: x = sat16((x*gain_q15 + 2^14) >> 15)                (when rotator bypassed)
//   imbalance: i' = sat16((m[0]*i + m[1]*q + 2^13) >> 14), q' = sat16((m[2]*i + m[3]*q + 2^13) >> 14)
//              ({16384,0,0,16384} is an EXACT identity under this rounding)
//   dc:        out = sat16(x' + dc)                                (also present in pad/gated output)
//   pos advances mod period (period > ring_len emits the zero pad: ARB Period / Idle Interval /
//   trigger-off); the rotator phase keeps advancing through pad and gated regions (time keeps
//   passing at the DAC).
// Pulse-mode gate width/period counters and trigger plumbing: TODO with the Pulse mode work.
// ---------------------------------------------------------------------------------------------
struct vsg_txpb {
	const int16_t *ring;	// cs16 loop buffer (DDR)
	uint32_t ring_len;	// complex samples of signal in the ring
	uint32_t period;	// loop period incl. zero pad; 0 -> ring_len
	uint32_t pos;		// cursor in [0, period)
	uint32_t rot_phase;	// Frequency Offset / digital tune rotator
	uint32_t rot_dphase;
	uint32_t conj;		// Invert Spectrum
	int16_t gain_q15;	// Level / Output-Signal-Average correction / Level Offset (always applied)
	int16_t m_q14[4];	// [ii iq qi qq]
	int16_t dc_i;		// I/Q Offset impairment, DAC counts
	int16_t dc_q;
	uint32_t gate_on;	// hard gate (burst on/off)
};

void vsg_tx_playback(struct vsg_txpb *st, int16_t *dst, uint32_t n);

// ---------------------------------------------------------------------------------------------
// RNG — xoshiro128++ (spec §0: seedable everywhere a Seed field exists in the UI).
// ---------------------------------------------------------------------------------------------
struct vsg_rng {
	uint32_t s[4];
};

void vsg_rng_seed(struct vsg_rng *r, uint64_t seed);	// splitmix64 expansion; any seed ok
uint32_t vsg_rng_u32(struct vsg_rng *r);

// ---------------------------------------------------------------------------------------------
// K-R6 fir_cc — complex-taps FIR (channel filter / multipath impairment).
// Same quantization guards as K-R5, applied to sum(|re|+|im|) per tap set so int32 accumulation
// cannot overflow. Streaming with ntaps-1 history. Keep ntaps <= 128 at full rate (spec).
// ---------------------------------------------------------------------------------------------
struct vsg_fircc {
	uint32_t ntaps;		// padded to a multiple of 4
	int32_t shift;
	int16_t *tr;		// reversed real parts
	int16_t *ti;		// reversed imag parts
	int16_t *hist;
	int16_t *work;
	uint32_t max_n;
};

int vsg_fircc_init(struct vsg_fircc *f, const float *taps_iq /* ntaps (re,im) pairs */, uint32_t ntaps, uint32_t max_n);
void vsg_fircc_reset(struct vsg_fircc *f);
void vsg_fircc_free(struct vsg_fircc *f);
void vsg_fircc_run(struct vsg_fircc *f, const int16_t *x, uint32_t n, int16_t *dst);

// K-C1 companion: "Generate Multipath" helper — exponential-decay Rayleigh taps, unit total power,
// tap 0 forced to the strongest (LOS-ish) so the filter stays roughly causal-flat.
void vsg_multipath_gen(float *taps_iq, uint32_t ntaps, double decay_per_tap_db, uint32_t seed);

// ---------------------------------------------------------------------------------------------
// K-R7 fft_i16 / ifft_i16 — fixed-point FFT, 64..4096, radix-4 (+ one radix-2 stage for odd
// powers), Q15 twiddles, Stockham autosort (out-of-place ping-pong, no bit reversal).
// Block-floating-point: each stage pre-scans max |re/im| and downshifts 0..2 bits as needed;
// *block_exp accumulates the shifts, so buf * 2^block_exp = the unnormalized DFT.
// Inverse = conjugated twiddles, no 1/N (fold it via block_exp).
// ---------------------------------------------------------------------------------------------
struct vsg_fft_plan {
	uint32_t n;
	uint32_t log2n;
	int inverse;
	int16_t *tw;		// per-stage twiddles, init-time layout
	int16_t *tmp;		// ping-pong buffer, n cs16
};

int vsg_fft_init(struct vsg_fft_plan *p, uint32_t log2n /* 6..12 */, int inverse);
void vsg_fft_free(struct vsg_fft_plan *p);
void vsg_fft_run(struct vsg_fft_plan *p, int16_t *buf /* in/out, n cs16 */, int *block_exp);

// ---------------------------------------------------------------------------------------------
// K-C4 gauss_pool_build — seeded Gaussian pool: N(0,1) pairs (Box-Muller in double at config
// time — statistically equivalent to the spec's Ziggurat, which only matters for speed),
// band-limited by a frequency-domain mask (double FFT), normalized to -12 dBFS average power.
// len must be a power of two, >= 65536 recommended (spec: >= 256k samples).
// ---------------------------------------------------------------------------------------------
int vsg_gauss_pool_build(int16_t *pool, uint32_t len, double bw_frac /* occupied BW as fraction of fs, (0,1] */, uint32_t seed);

// ---------------------------------------------------------------------------------------------
// K-R8 noise_add — AWGN pool playback + add. Each call re-draws a random pool offset (so the
// cycle doesn't tone up); x == NULL plays the pool alone (AWGN mode). Saturating add.
// gain_q15 comes from the SNR calculation against the pool's -12 dBFS reference level.
// ---------------------------------------------------------------------------------------------
struct vsg_noise {
	const int16_t *pool;
	uint32_t len;		// power of two
	uint32_t pos;
	struct vsg_rng rng;
};

void vsg_noise_init(struct vsg_noise *st, const int16_t *pool, uint32_t len, uint32_t seed);
void vsg_noise_add(struct vsg_noise *st, const int16_t *x, int16_t *dst, uint32_t n, int16_t gain_q15);

// ---------------------------------------------------------------------------------------------
// K-C8 phase_noise — multiplicative phase-noise impairment: white Gaussian phase (seeded pool,
// offset re-drawn per call like K-R8) -> single-pole lowpass at bw_hz -> scaled so the integrated
// DSB phase power equals dbc (dB below the carrier, small-angle: sideband/carrier = phase
// variance in rad^2) -> per-sample phase rotation of the stream through the shared cexp LUT
// (K-R1 mix rounding, unity gain). A fill-time pass composed after K-R9 and before K-R8 C/N in
// the playback pump; dbc == 0 means OFF and is the CALLER's gate — init rejects it (a 0 dBc
// "impairment" would be a full-power rotation). pool_len power of two >= 1024; bw < 0.45 * fs.
// ---------------------------------------------------------------------------------------------
struct vsg_pnoise {
	int16_t *pool;		// white Gaussian pool, real int16 (owned; vsg_pnoise_free releases)
	uint32_t len;		// power of two
	uint32_t pos;
	struct vsg_rng rng;
	uint32_t alpha_q31;	// single-pole coefficient, round((1 - exp(-2*pi*bw/fs)) * 2^31)
	int64_t y;		// filter state, Q15 pool counts
	int64_t g_q24;		// filter state -> uint32 phase turns, Q24 scale
};

int vsg_pnoise_init(struct vsg_pnoise *st, uint32_t pool_len, double fs, double bw_hz, double dbc, uint32_t seed);
void vsg_pnoise_free(struct vsg_pnoise *st);
void vsg_pnoise_run(struct vsg_pnoise *st, const int16_t *x, int16_t *dst, uint32_t n);

// ---------------------------------------------------------------------------------------------
// K-R10 resamp_farrow — cubic (Catmull-Rom) Farrow arbitrary-ratio resampler, scalar (built for
// ppm-scale rate error / rate matching; for big ratio changes resample offline — spec note).
// ratio = input samples per output sample, unsigned Q32.32. Returns outputs produced.
// ---------------------------------------------------------------------------------------------
struct vsg_farrow {
	uint64_t phase;		// Q32.32 read position within (history ++ current input)
	int16_t hist[8];	// 4 complex history samples
	uint32_t nhist;
};

void vsg_farrow_init(struct vsg_farrow *st);
uint32_t vsg_resamp_farrow(struct vsg_farrow *st, const int16_t *x, uint32_t n_in, int16_t *dst, uint32_t max_out, uint64_t ratio_q32);

// ---------------------------------------------------------------------------------------------
// K-S3 crc_gen — bit-reflected generic CRC over a packed LSB-first bit stream.
// poly is the REFLECTED polynomial (and init is the reflected register preset). Presets:
// BLE CRC-24 poly 0xDA6000 with the advertising init 0x555555 reflected to 0xAAAAAA — the
// returned CRC transmits LSB-first (append bytes crc, crc>>8, crc>>16, matching the on-air
// order); 802.11 FCS CRC-32 poly 0xEDB88320 (init 0xFFFFFFFF, xorout 0xFFFFFFFF).
// ---------------------------------------------------------------------------------------------
#define VSG_CRC24_BLE_POLY 0xDA6000u
#define VSG_CRC24_BLE_INIT_ADV 0xAAAAAAu	// BLE advertising CRC init 0x555555, reflected
#define VSG_CRC32_POLY 0xEDB88320u

uint32_t vsg_crc_bits(const uint8_t *bits_packed, uint32_t nbits, uint32_t poly_reflected, uint32_t init, uint32_t xorout);

// ---------------------------------------------------------------------------------------------
// K-S4 whiten_ble — BLE data whitening (Vol 6 Part B 3.2), x^7+x^4+1: register position 0 preset
// to 1, positions 1..6 = channel index MSB..LSB; output taken from position 6, feedback re-enters
// position 0 and toggles position 4. In place, self-inverse. Byte-exact with the on-air-proven
// ismmon receiver (real-capture-validated whitening sequences).
// K-S5 scramble_11 — 802.11 frame-synchronous scrambler, x^7+x^4+1, 7-bit init. In place;
// applying twice with the same init restores the input.
// ---------------------------------------------------------------------------------------------
void vsg_whiten_ble(uint8_t *bits_packed, uint32_t nbits, uint32_t channel_index);
void vsg_scramble_11(uint8_t *bits_packed, uint32_t nbits, uint32_t init7);

// ---------------------------------------------------------------------------------------------
// K-S8 packet_ble — BLE LE 1M packet assembler: preamble | AA | whitened(PDU + CRC-24), packed
// LSB-first in transmit order (a packed LSB-first bit stream of bytes IS the byte sequence).
// crc_init is the spec/UI convention (0x555555 for advertising; reflected internally); the
// whitening is keyed by channel_index (37/38/39 for the advertising channels). bits_out must
// hold (5 + pdu_len + 3) bytes; returns the bit count = (5 + pdu_len + 3) * 8.
// vsg_ble_adva derives the beacon's stable static-random AdvA (C0:FF:EE:xx:xx:xx, low 24 bits =
// FNV-1a of the name) in on-air LSB byte order: adva[5] = 0xC0 (two MSBs 11 = static random).
// ---------------------------------------------------------------------------------------------
#define VSG_BLE_ADV_AA 0x8E89BED6u
#define VSG_BLE_CRC_INIT_ADV 0x555555u

uint32_t vsg_packet_ble(const uint8_t *pdu, uint32_t pdu_len, uint32_t aa, uint32_t channel_index, uint32_t crc_init, uint8_t *bits_out);
void vsg_ble_adva(const char *name, uint8_t adva[6]);

// ---------------------------------------------------------------------------------------------
// K-S6 convenc_k7 — K=7 rate-1/2 convolutional encoder (g0 = 0133, g1 = 0171, g0 bit first) with
// 802.11 puncturing. Encodes a whole packet from zero state (add tail bits yourself).
// Returns output bit count. rate: 0 = 1/2, 1 = 2/3, 2 = 3/4.
// ---------------------------------------------------------------------------------------------
uint32_t vsg_convenc_k7(const uint8_t *bits_in, uint32_t nbits, int rate, uint8_t *bits_out);

// ---------------------------------------------------------------------------------------------
// K-S7 interleave_11 — 802.11 per-symbol block interleaver. Table built at config time from the
// two-permutation formula; runtime is a bit gather. table has ncbps entries: out bit j takes
// in bit table[j].
// ---------------------------------------------------------------------------------------------
int vsg_interleave11_table(uint32_t ncbps, uint32_t nbpsc, uint16_t *table);
void vsg_interleave_bits(const uint8_t *bits_in, uint8_t *bits_out, const uint16_t *table, uint32_t nbits);

// ---------------------------------------------------------------------------------------------
// K-S10 ofdm_grid — resource-grid fill engine (Symbol Editor semantics): resources applied in
// list order so later entries overwrite earlier (pilots-after-payload), then guards + DC nulled.
// Grid is nsym * nfft cs16, frequency domain, bin 0 = DC, negative frequencies wrapped
// (subcarrier index k in [-nfft/2, nfft/2) maps to bin (k + nfft) % nfft).
// ---------------------------------------------------------------------------------------------
struct vsg_ofdm_res {
	uint32_t enabled;
	uint32_t sym0, sym1;			// inclusive symbol range
	const int16_t *sc;			// subcarrier indices, signed
	uint32_t nsc;
	uint32_t is_iq;				// 0: bits through mt; 1: custom IQ list
	const struct vsg_modtable *mt;
	struct vsg_lfsr *pn;			// bit source; NULL -> bits/nbits cycled
	const uint8_t *bits;
	uint32_t nbits;
	const int16_t *iq;			// custom IQ (cycled), niq points
	uint32_t niq;
	int16_t scalar_q15;			// per-resource scale (32767 = unity-ish)
};

void vsg_ofdm_grid_fill(int16_t *grid, uint32_t nsym, uint32_t nfft, uint32_t guard_lo, uint32_t guard_hi, uint32_t null_dc,
			const struct vsg_ofdm_res *res, uint32_t nres);

// ---------------------------------------------------------------------------------------------
// K-S11 ofdm_asm — CP + raised-cosine window + overlap-add symbol assembly.
// Per symbol emits cp_len + nfft samples; the win_len-sample falling edge overlaps into the next
// symbol (or the flush). Symbols arrive as ifft_i16 output + block exponent; each is normalized
// to norm_exp before windowing (norm_exp >= max expected block_exp, set at init).
// ---------------------------------------------------------------------------------------------
struct vsg_ofdm_asm {
	uint32_t nfft, cp_len, win_len;
	int norm_exp;
	int16_t *win;		// rising edge, win_len Q15
	int16_t *tail;		// win_len complex overlap carry
	uint32_t have_tail;
};

int vsg_ofdm_asm_init(struct vsg_ofdm_asm *a, uint32_t nfft, uint32_t cp_len, uint32_t win_len, int norm_exp);
void vsg_ofdm_asm_free(struct vsg_ofdm_asm *a);
uint32_t vsg_ofdm_asm_symbol(struct vsg_ofdm_asm *a, const int16_t *sym, int block_exp, int16_t *dst);	// returns samples emitted
uint32_t vsg_ofdm_asm_flush(struct vsg_ofdm_asm *a, int16_t *dst);					// final tail (win_len samples)

// ---------------------------------------------------------------------------------------------
// K-C3 multitone_build — tones on the IFFT grid at integer-bin spacing, Newman (parabolic) or
// seeded-random phases, optional notch, rendered via double-precision IFFT, scaled so average
// power hits -12 dBFS (or peak-limited if the PAPR exceeds the headroom). Output is one nfft-long
// cs16 loop buffer for K-R9. Reports achieved PAPR.
// ---------------------------------------------------------------------------------------------
int vsg_multitone_build(uint32_t nfft, uint32_t ntones, uint32_t spacing_bins, int newman, uint32_t seed,
			uint32_t notch_center_off, uint32_t notch_tones, int16_t *dst, double *papr_db);

// ---------------------------------------------------------------------------------------------
// K-C6 arb_load — file ingest into a DDR-resident cs16 buffer (malloc'd, caller frees).
// csv: "I,Q" per line (any numeric scale; auto-scaled to +-peak_q15 if peak_q15 > 0, else values
// are taken as already-scaled counts). bin: raw interleaved cs16 or cf32. wav: 2-channel PCM16 or
// float32. Midas Blue and .seq containers: not implemented yet.
// ---------------------------------------------------------------------------------------------
int vsg_arb_load_csv(const char *path, int16_t peak_q15, int16_t **out, uint32_t *n_out);
int vsg_arb_load_bin(const char *path, int is_f32, int16_t peak_q15, int16_t **out, uint32_t *n_out);
int vsg_arb_load_wav(const char *path, int16_t **out, uint32_t *n_out, uint32_t *rate_out);

// ---------------------------------------------------------------------------------------------
// K-C7 sweep_sched — control plane. Step sweep: linear interpolation of {freq, level, dwell}
// anchor points onto nout steps. Ramp sweep: K-R1 chirp parameters for span/sweep-time.
// ---------------------------------------------------------------------------------------------
struct vsg_sweep_pt {
	double freq_hz;
	double level_db;
	double dwell_us;
};

void vsg_sweep_interp(const struct vsg_sweep_pt *pts, uint32_t npts, struct vsg_sweep_pt *out, uint32_t nout);
void vsg_ramp_sweep_calc(double span_hz, double sweep_s, double fs, uint32_t *dphase0, int32_t *ddphase);

// ---------------------------------------------------------------------------------------------
// K-R11 vector utilities. n_elems counts int16 elements (pass 2n for cs16 buffers);
// vpow_sum counts complex samples.
// ---------------------------------------------------------------------------------------------
void vsg_vscale(const int16_t *x, int16_t *dst, uint32_t n_elems, int16_t gain_q15);	// sat16((x*g + 2^14) >> 15)
void vsg_vconj(const int16_t *x, int16_t *dst, uint32_t n);				// negate Q lane, saturating
void vsg_vadd(const int16_t *a, const int16_t *b, int16_t *dst, uint32_t n_elems);	// saturating add
int16_t vsg_vmax_abs(const int16_t *x, uint32_t n_elems);				// saturating |x| max (ARB Auto Scale)
uint64_t vsg_vpow_sum(const int16_t *x, uint32_t n);					// sum(I^2 + Q^2) (Output Signal Average)
void vsg_f32_to_cs16(const float *x, int16_t *dst, uint32_t n_elems);			// round-to-nearest-even at 32768.0 full scale, saturate
void vsg_cs16_to_f32(const int16_t *x, float *dst, uint32_t n_elems);			// x / 32768.0
void vsg_vfill_zero(int16_t *dst, uint32_t n_elems);

// ---------------------------------------------------------------------------------------------
// SigMF sidecar — describe an IQ recording with a SigMF v1.2.0 .sigmf-meta document. When
// dataset is set the raw IQ lives in its own file (named by core:dataset) and the document is a
// SigMF Non-Conforming Dataset, so the recorder's existing .cs16/.cf32 output is left untouched.
// Pure string generation (no device, no I/O) so it is proven off-board by the qemu selftest.
// ---------------------------------------------------------------------------------------------
struct vsg_sigmf_meta {
	const char *datatype;			// SigMF core:datatype, e.g. "ci16_le" or "cf32_le" (required)
	const char *dataset;			// core:dataset — NCD data filename; NULL for a conforming pair
	uint64_t    sample_rate;		// Hz
	int64_t     frequency;			// capture centre frequency, Hz
	uint32_t    num_channels;		// core:num_channels; 0 is treated as 1
	int         gain_db;			// RFNM RX gain -> rfnm:gain_db
	const char *rx_path;			// RFNM RX antenna path -> rfnm:rx_path; NULL to omit
	const char *datetime;			// core:datetime, ISO-8601 UTC capture start; NULL to omit
	const char *hw;				// core:hw; NULL for the RFNM Lime default
	const char *author;			// core:author; NULL for "RFNM"
	const char *recorder;			// core:recorder; NULL for "vsgd"
	const char *description;		// core:description; NULL to omit
};

// Emit the .sigmf-meta JSON for m into out[cap]. Returns the JSON length (excluding the NUL),
// or -1 if it does not fit (out is then left NUL-terminated but truncated).
int vsg_sigmf_meta_json(const struct vsg_sigmf_meta *m, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
