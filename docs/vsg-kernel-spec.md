# Signal Generation Kernel Spec — i.MX8MP (Cortex-A53 / NEON, no DSP, no GPU)

Target: replicate VSG60 signal-generation functionality. All runtime kernels emit **int16**.
Design point: 50 MS/s complex max, ≤40 MHz usable BW, buffer-fill fast + one hard-real-time playback path.

---

## 0. Conventions (apply to every kernel)

| Item | Convention |
|---|---|
| Sample format `cs16` | Interleaved complex int16, I then Q, Q15 (±32767 = ±1.0). Planar variant allowed per-kernel; interleaved is canonical at boundaries. |
| Real format `s16` | int16 Q15 unless a kernel states Q14. |
| Phase | `uint32` turns: 2^32 ≡ 2π. Per-sample increment `dphase = round(f/fs · 2^32)`. Wraps for free. |
| Accumulators | int32 for FIRs ≤ 64 taps/phase (Q15×Q15 → Q30); int64 for reductions. Round-half-up shift, then saturate to int16. |
| Headroom | Internal signals target −3 dBFS single-carrier, −12 dBFS for OFDM/multitone/AWGN (PAPR). Final level set only in K-R9 playback. Every kernel takes an output shift/gain so headroom policy stays in one place. |
| Tap format | int16, per-bank Q-format + shift stored alongside taps (quantized at config time from float design). |
| State | All kernels are streaming: explicit `state*` in/out, no hidden globals, restartable at any block boundary. Block size flexible (suggest 1–16 k samples, L1-friendly). |
| RNG | xoshiro128++, `uint32 state[4]`, seedable (VSG60 exposes seeds for repeatability — preserve this everywhere a Seed field exists in the UI). |
| Threading | Kernels are single-stream; parallelism = independent blocks/frames on different cores. Only K-R9 is deadline-critical. |

Signatures below are C-flavored but non-binding — keep argument sets, choose your own struct layout.

---

## 1. Scope tradeoff (no MATLAB, no srsRAN)

| Tier | Modes | Decision |
|---|---|---|
| Native, full | CW, AM, FM, Pulse, Multitone, Step Sweep, Ramp Sweep, AWGN, Digital Mod (PSK/QAM/ASK/FSK, custom I/Q map, APSK, differential, offset-Q, MSK/GMSK via settings), generic OFDM + symbol-editor semantics, ARB playback, Streaming, impairments | Implement with kernels below |
| Native, phase 2 | Bluetooth LE, 802.11a | All bit-domain pieces are small scalar kernels (S-group); reuses R-group entirely |
| Native, phase 3 (optional) | 802.11n/ac | Same machinery + more preamble/MCS tables; BCC only |
| Approximated | LTE | Generic-OFDM presets (15 kHz spacing, RB-shaped occupancy, CP ratios) — correct spectral shape/ACLR stimulus, **not decodable**. Decodable LTE later via ARB files rendered offline (this same library compiles on x86; or a numpy script) |
| Dropped | 802.11ax | LDPC encoder not worth it on-target; ARB path if ever needed |

Build the library as portable C with NEON specializations selected at init — the identical code becomes your PC-side "render to ARB file" tool for anything heavy.

---

## 2. Group R — Runtime sample-domain kernels (hot path, NEON, int16 out)

### K-R1 `nco_gen` — NCO / rotator / chirp
The workhorse: CW, mixing, frequency offset, FM/FSK back-end, ramp sweep.
- **In:** `src` = `cs16*` or NULL (NULL ⇒ generate pure tone; non-NULL ⇒ rotate/mix src)
- **Out:** `dst cs16[n]`
- **State:** `phase uint32` (in/out), `dphase uint32` (in/out)
- **Params:** `n`, `ddphase int32` (per-sample increment of dphase; 0 = fixed tone, ≠0 = linear chirp), `gain_q15`
- **Notes:** sin/cos from 1024-entry quarter-wave `cs16` LUT + linear interp (16-bit fraction) → spurs < −90 dBc. Vectorize: phases have no loop-carried dependency for ddphase = 0 (`phase_i = phase0 + i·dphase`); for chirp use closed form `phase0 + i·dphase + i(i−1)/2·dd`. Fuse the complex multiply when `src ≠ NULL`.

### K-R2 `shape_osc` — low-frequency modulation oscillator
AM/FM "Shape" dropdown: Sine / Triangle / Square / Ramp.
- **In:** `lut s16[1024]` (selected shape, built at config)
- **Out:** `dst s16[n]` Q15
- **State:** `phase uint32`, `dphase uint32`
- **Notes:** LUT + lerp; rates are Hz–kHz so precision is trivial. Square gets a few-sample raised-cosine edge in the LUT to bound spectrum.

### K-R3 `env_mul` — real envelope × complex signal
AM apply, pulse shaping of bursts, window multiplies.
- **In:** `x cs16[n]`, `env s16[n]` **Q14** (unity = 16384, so AM's (1 + m·s) ∈ [0,2] fits)
- **Out:** `dst cs16[n]` (product >> 14, saturate)
- **Params:** `n`
- **Notes:** for AM, precompute `env[i] = 16384 + (depth_q14 · s[i] >> 15)` — fold that into this kernel as an optional `(offset, depth, s16* shape)` fast path to skip a pass.

### K-R4 `pm_exp` — phase-modulation integrator + exp
FM, and the back-end of every FSK/GFSK/MSK/BLE chain.
- **In:** `freq s16[n]` Q15 (instantaneous frequency, normalized)
- **Out:** `dst cs16[n]`
- **State:** `phase uint32`
- **Params:** `k_dev uint32` (phase step at full-scale input: `round(f_dev/fs · 2^32)`), `gain_q15`
- **Math:** `phase += (int64)freq[i] · k_dev >> 15;` then LUT sin/cos (share K-R1's LUT).
- **Notes:** sequential dependency. Vectorize as: (1) NEON block prefix-sum of `freq·k_dev` (log-step add within 8 lanes, scalar carry between blocks), (2) vectorized LUT lookup + lerp. ~2 passes, still fast.

### K-R5 `firinterp_rc` — polyphase interpolating FIR, real taps × complex data
**The most important kernel.** Digital Mod pulse shaping (RRC/Gaussian/rect/half-sine/custom), FSK frequency-pulse shaping, general upsampling.
- **In:** `syms` — `cs16[nsym]` (complex symbols) *or* `s16[nsym]` (real, for FSK freq impulses; same skeleton, half the MACs)
- **Out:** `dst[nsym · L]` (cs16 or s16 matching input)
- **State:** history of `ntaps_pp − 1` input samples
- **Params:** `L` (oversample 2–16), `taps` laid out polyphase: `s16 taps[L][ntaps_pp]`, per-bank `shift`, `nsym`
- **Notes:** per output sample = one `ntaps_pp`-tap dot product (e.g. 33-tap RRC @ L=4 → 9 MACs/output). int32 accum, round, sat. NEON: process 4 outputs of the same phase bank simultaneously, or 8-lane `smlal`/`smlal2` down one bank. This kernel sets your max symbol rate — budget it first.
- **Offset-Q option:** flag `oq_stagger` — delay Q path by L/2 output samples (needed for OQPSK / half-sine MSK route). Implement as a Q-lane delay line inside the kernel, not a separate pass.

### K-R6 `fir_cc` — complex-taps FIR
Channel filter / multipath impairment; AWGN band-limiting when done at runtime.
- **In:** `x cs16[n]`, `taps cs16[ntaps]` + shift
- **Out:** `dst cs16[n]`
- **State:** `ntaps − 1` history
- **Notes:** 4 real MACs/tap. Same NEON skeleton as K-R5 without polyphase. Keep `ntaps ≤ 128` at full rate or run it at fill time, not in the RT path.

### K-R7 `fft_i16` / `ifft_i16` — fixed-point FFT, 64–4096
OFDM core, Multitone builder, AWGN spectral shaping, phase-noise profile rendering.
- **In/Out:** `buf cs16[nfft]` in-place (or out-of-place Stockham — implementer's choice)
- **Params:** `log2n` (6–12), `dir`
- **Out (extra):** `block_exp int*` — block-floating-point exponent accumulated by per-stage conditional >>1 scaling
- **Notes:** radix-4 (+ one radix-2 stage for odd powers), Q15 twiddles. BFP keeps ~13.5 effective bits at N=4096 — fine for TX EVM. Also provide a float32 build of the same routine for config-time builders (or link pffft for that side only).

### K-R8 `noise_add` — AWGN pool playback + add
AWGN impairment at target SNR; AWGN mode uses the pool directly (x = NULL).
- **In:** `x cs16[n]` or NULL, `pool cs16[pool_len]` (pre-generated, band-limited, unit-power — see K-C4)
- **Out:** `dst cs16[n]`
- **State:** `rng uint32[4]`, pool read offset
- **Params:** `gain_q15` (from SNR calc), `n`
- **Notes:** read pool at a randomized stride/offset re-drawn each block so the cycle doesn't tone up; saturating add. Pool ≥ 256k samples.

### K-R9 `tx_playback` — fused real-time output pass ★ hard deadline
The only kernel with a deadline. One memory pass: ring buffer → DAC frame.
- **In:** `ring cs16[]` + read cursor (+ loop length, period-pad rule: emit zeros for `period − len` — covers ARB Period, Idle Interval, single-trigger off periods)
- **Out:** `dac int16[2n]` interleaved (or your radio's frame format — keep the pack step inside this kernel)
- **State:** cursor, rotator phase, gate/trigger state
- **Params (all optional, branch-free config):**
  - rotator `dphase` (Frequency Offset impairment; Low-Spur-style digital tuning)
  - `conj` flag (Invert Spectrum)
  - `gain_q15` (Level, Output-Signal-Average correction, Level Offset)
  - I/Q impairment: `M q14[2][2]` (phase/amp imbalance as a 2×2 real matrix) + `dc_i, dc_q int16` (I/Q Offset in counts)
  - hard gate (Pulse trigger, burst on/off)
- **Notes:** run on an isolated A53 (`isolcpus`, SCHED_FIFO), non-temporal stores. Everything here is one multiply-accumulate chain per sample — budget ≈ 12–16 ops/sample; trivially meets 50 MS/s on one core.

### K-R10 `resamp_farrow` — arbitrary-ratio resampler
Sample-rate-error (ppm) impairment; rate matching file-rate → DAC-rate.
- **In:** `x cs16[n_in]`
- **Out:** `dst cs16[≤n_out_max]`, returns count produced
- **State:** fractional phase `uint32 Q32`, 4-sample history
- **Params:** `ratio uq32.32` (step per output)
- **Notes:** cubic Farrow, 4 taps × 3 polynomial MACs per lane. For ppm-scale offsets image rejection is a non-issue; for big ratio changes prefer offline resample (VSG60 recommends the same for Streaming).

### K-R11 Vector utilities (each trivial, all NEON, fuse into neighbors when possible)
- `vconvert` — f32↔cs16 interleaved, int16↔int16 with shift (ARB/WAV/bin ingest, DAC pack)
- `vscale` — `dst = x · g_q15` (I/Q Scale %)
- `vconj`, `vadd` (saturating)
- `vmax_abs(x, n) → int16` — reduction for ARB **Auto Scale**
- `vpow_sum(x, n) → uint64` — Σ(I²+Q²) for **Output Signal Average** and AWGN SNR calibration
- `vfill_zero` / gated copy — Pulse mode envelope, guard gaps
- **Notes:** reductions run at file-load/config time; converts run at fill time; only `vscale`-class work belongs in K-R9's fused pass anyway.

---

## 3. Group S — Symbol/bit-domain kernels (scalar C is fine; ~ns per bit)

### K-S1 `pn_lfsr`
- **In/State:** polynomial select {PN7, PN9, PN15, custom mask}, `seed` (UI-settable), bit count
- **Out:** packed bits `uint8[⌈n/8⌉]`
- **Notes:** PN9/PN15 periods are short (511 / 32767) — generate one full period at config time and cycle the buffer; byte-table LFSR if generated live.

### K-S2 `map_bits` — constellation mapper
- **In:** packed bits, `nsym`, `ModTable` = `{bps, cs16 points[2^bps]}` (built by K-C2 — covers PSK/QAM/ASK, **arbitrary custom tables, APSK**), `DiffState*` (optional differential-encoding state machine per the Custom I/Q Editor)
- **Out:** `syms cs16[nsym]`
- **Notes:** table lookup + optional state transition. Offset-Q is *not* here — it's K-R5's stagger flag.

### K-S3 `crc_gen` — bit-reflected generic CRC
- **In:** payload bits, poly/init/xorout config
- **Out:** CRC bits appended
- **Presets:** CRC-24 (BLE, init from UI), CRC-32 (802.11 FCS)

### K-S4 `whiten_ble` — BLE data whitening LFSR (x⁷+x⁴+1, init from Channel Index)
- **In/Out:** bits in place (PDU + CRC, per spec ordering)

### K-S5 `scramble_11` — 802.11 frame-synchronous scrambler (x⁷+x⁴+1, 7-bit init)
- **In/Out:** bits in place; `init` param (Scrambler Initialization UI field)

### K-S6 `convenc_k7` — K=7 rate-1/2 BCC + puncturing
- **In:** bits, generator pair (0133, 0171), puncture pattern select (→ rates 1/2, 2/3, 3/4)
- **Out:** coded bits
- **Notes:** covers all 802.11a rates and n/ac BCC MCS.

### K-S7 `interleave_11` — 802.11 block interleaver
- **In:** coded bits per OFDM symbol, `(n_bpsc, n_cbps)` selects a precomputed permutation table
- **Out:** interleaved bits
- **Notes:** tables generated at config time from the two-permutation formula; runtime = gather.

### K-S8 `packet_ble` — BLE packet assembler
- **In:** mode/PHY (1M etc.), Access Address, PDU source (PN via K-S1 with seed+byte count, or custom bytes), CRC on/off + init, whitening on/off, Channel Index
- **Out:** final over-the-air bit string (preamble | AA | PDU | CRC, whitened per spec)
- **Feeds:** bits → NRZ ±1 freq impulses → K-R5 (Gaussian taps, BT & filter-length from UI) → K-R4 (`k_dev` from FSK modulation index) → cs16 burst + Idle Interval zeros.

### K-S9 `frame_11a` — 802.11a PPDU assembler (n/ac in phase 3)
- **In:** rate select, data source (PN/custom), byte count, service/pad/tail handling
- **Out:** frequency-domain symbol stream (via K-S5→S6→S7→S2) handed to K-S10; L-STF/L-LTF/L-SIG time-domain blocks **precomputed once** as cs16 and concatenated
- **Notes:** pilots inserted via grid-overwrite exactly like OFDM resources (polarity from the 127-bit pilot sequence).

### K-S10 `ofdm_grid` — resource-grid fill engine (the Symbol Editor semantics)
- **In:** ordered `Resource[]`: `{enabled, symbol_range, subcarrier_indices, data_type(Bits|IQ), ModTable*, scalar_q15, bit_source(PN9/PN15/custom+seed), custom_iq list}`; FFT size; guard-band L/R; Null-DC flag
- **Out:** `grid cs16[nsym][nfft]` (frequency domain), filled **in list order so later resources overwrite earlier** (pilots-after-payload rule from the manual), then guards/DC nulled
- **Notes:** frame-time, not sample-rate — scalar code fine. Keep float internally if convenient; quantize on write.

### K-S11 `ofdm_asm` — CP + window + concatenate
- **In:** per-symbol `ifft_i16` output (+ block exponents), `cp_len` (from GI %), `win_len` (Window Length % of GI), RC window table `s16`
- **Out:** contiguous cs16 waveform: prepend CP, apply raised-cosine edges with **overlap-add across symbol boundaries**, normalize block exponents to a common headroom, append Idle Interval zeros
- **Notes:** memory-movement bound — fuse the window multiply and exponent-normalizing shift into the copy-out of K-R7.

---

## 4. Group C — Config-time builders (float internally, run once per settings change; outputs quantized to int16 tables/buffers)

- **K-C1 `firdes`** — RRC(α, span), Gaussian(BT, span), rectangular, half-sine, custom taps from editor/CSV → normalize DC gain → quantize to Q15 polyphase banks + shifts for K-R5. Also complex channel-filter taps and the **Generate Multipath** helper (exponential-decay taps, delay spread, seeded RNG) for K-R6.
- **K-C2 `const_build`** — PSK/QAM/ASK tables; APSK from ring list `{n_states, r/r0, phase}`; custom CSV import; differential-encoding transition table; validation (power normalize to headroom convention).
- **K-C3 `multitone_build`** — tone phases: parabolic (Newman) / random(seed); apply notch (null tones inside Notch Width); place tones on IFFT grid at Freq Spacing; float IFFT; scale for measured PAPR to −12 dBFS; quantize → loop buffer for K-R9. (count·spacing ≤ 40 MHz check.)
- **K-C4 `gauss_pool_build`** — Ziggurat N(0,1) pairs (seeded) → band-limit to Bandwidth (freq-domain mask + IFFT, or K-R6 with designed LPF) → normalize to unit average power at −12 dBFS → quantize pool of Length samples for K-R8.
- **K-C5 `lut_build`** — sin/cos quarter-wave LUT, shape-oscillator LUTs, RC window tables, interleaver permutation tables, 802.11 preamble time-domain blocks, BLE preamble bits.
- **K-C6 `arb_load`** — parsers: CSV (I,Q per line), .bin/.dat/.iq (int16 & f32 interleaved), 2-channel WAV (PCM16/float32), Midas Blue (.tmp/.prm, type-1000, x_delta → sample rate), .seq sequence container `{arb-block | constant(I,Q,count) | freq-switch(f)}` → convert (K-R11) → Auto-Scale / avg-power reductions → resident cs16 buffer + metadata. Freq-switch entries become **retune events** in the playback schedule (200 µs settle budget), not samples.
- **K-C7 `sweep_sched`** — Step Sweep: `{freq, level, dwell}` table with linear interpolation over Points; pure control-plane, drives retunes + K-R9 gain. Ramp Sweep: compute `ddphase` for K-R1 chirp (span ≤ IBW), sweep-time/period gating.
- **K-C8 `phase_noise_build`** *(deferred impairment)* — user L(f) curve 1 kHz–2 MHz → synthesize shaped-noise generator (IFFT of masked noise into a cyclable phase record) → runtime = K-R8-style pool read feeding a small-angle rotate `(1, φ)` or full K-R4. Park until impairments phase.

---

## 5. Mode → kernel composition (runtime chain)

| Mode | Chain |
|---|---|
| CW | K-R9 alone (DC buffer + rotator) |
| AM | K-R2 → K-R3(offset+depth fast path) → K-R9 |
| FM | K-R2 → K-R4 → K-R9 |
| Pulse | gate state in K-R9 (width/period/trigger); no math |
| Multitone | K-C3 buffer → K-R9 |
| Step Sweep | K-C7 events → retune + K-R9 |
| Ramp Sweep | K-R1(chirp) → K-R9 |
| AWGN | K-C4 pool → K-R8(x=NULL) → K-R9 |
| Digital Mod (linear) | K-S1/custom → K-S2(±diff) → K-R5(±OQ) → K-R9 |
| Digital Mod (FSK/MSK/GMSK) | K-S1 → NRZ impulses → K-R5(real, Gauss/rect) → K-R4 → K-R9 |
| OFDM | K-S10 → K-R7 per symbol → K-S11 → K-R9 |
| Bluetooth LE | K-S8 → K-R5(real) → K-R4 → K-R9 |
| 802.11a | K-S9(S5,S6,S7,S2) → K-S10/S11 path → precomputed preamble concat → K-R9 |
| ARB / Streaming | K-C6 (+ double-buffered disk reads for streaming) → optional K-R10 → K-R9 |
| Impairments | pre-passes K-R6 / K-R8 / K-R10 at fill time; K-R1 rotator, conj, imbalance, offsets, gain all fused in K-R9 |

---

## 6. Build order & budget sanity

1. **K-R11, K-R1, K-R2/3/4, K-S1** → CW, AM, FM, Pulse, Ramp/Step Sweep live.
2. **K-R5, K-S2, K-C1, K-C2** → full Digital Mod incl. MSK/GMSK/OQPSK/APSK. *(Gate: K-R5 ≥ 60 MS/s output on one A53 core at 9 MACs/sample before proceeding.)*
3. **K-R7, K-S10, K-S11, K-C3** → OFDM + Multitone.
4. **K-C4, K-R8; K-C6, K-R9 hardening, K-R10** → AWGN, ARB, Streaming, the RT pipeline.
5. **K-S3/S4/S8** → BLE. **K-S5/S6/S7/S9** → 802.11a.
6. Impairments completion (K-R6 channel filter, K-C8 phase noise).

Worst hot loop at 50 MS/s (Digital Mod, L=4, 33-tap RRC): ~0.45 G real MACs/s complex-path → comfortably one A53 core in Q15 NEON. OFDM at 4096-FFT/50 MS/s fills faster than real time on a second core. Reserve core 0 for Linux/UI, core 1 pinned to K-R9, cores 2–3 for fill.
