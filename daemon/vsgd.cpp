// vsgd v2 — VSG daemon for the RFNM web GUI.
// HTTP control API on 127.0.0.1:7682 (nginx proxies /vsgapi/ -> here), TX engine =
// vsg generator -> seamless DDR ring -> K-R9 tx_playback -> librfnm TRANSPORT_LOCAL -> LA9310.
//
// v2 architecture (validation pending on-board; built off-board while the bench is busy):
// - The pump plays the ring through K-R9 (vsg_txpb): level, frequency offset (digital rotator),
//   IQ imbalance, DC offset, invert-spectrum and additive C/N noise are LIVE playback parameters
//   (no re-render, no stream restart).
// - A dedicated render thread builds rings in the background (vsg_gen_ring_spec seamless
//   planning). Waveform changes swap rings at a TX-buffer boundary while the old ring keeps
//   playing: no DAC starvation, no teardown.
// - Config deltas are classified: rate/tx toggles restart the stream; freq/power/path apply
//   live on the running channel; waveform params re-render + swap; playback params are per-buffer.
// - AWGN plays live through K-R8 (infinite, non-repeating); every other mode is a seamless ring.
// - Optional RX MONITOR (concurrent TX+RX in ONE process, DCS concurrent window 50-100 MS/s):
//   the RX lane is DECLARED in the session's bring-up apply (single-client stream contract:
//   one process owns the whole session; lanes are declared up front) and read by a monitor thread that never
//   applies. mon_path "loopback" on a TX-live session = the chip-internal RFE loopback (a
//   non-diverting TX sensor, rfnm_lime d7f0bcf). The monitor RX LO is declared fs/MON_LO_DIV
//   below the TX carrier so TX LO leak and receiver DC never share a bin; the PSD fold
//   compensates. The autonomous QEC loop (see "TX QEC engine") nulls TX LO leak + image from
//   the monitor's own measurements whenever TX runs; POST /qec just forces a re-null now.
//
// - Board TX policy (/rfnm/board.conf TX_ALLOWED, see daemon/boardconf.h): "none" refuses any
//   TX start, "all" is unrestricted. "embed" also refuses TX: the Lime FE has no embed TX leg
//   (#68, netlist-proven 2026-07-21 - the switch fabric's only TX egress is the SMA), so the
//   old embed-only carve-out cannot be honored by the hardware; refusing is the safe reading.
//   txpath "embed" is rejected under EVERY policy for the same reason - TX is SMA-only.
//   A policy-rejected config key keeps its previous value, the reply is 403 and
//   the document carries board/tx_policy/txpath_locked/last_error.
//
// API (webgui/API.md 4.3): GET/PUT /config = THE config document (flat keys = the historical
//   /set vocabulary; PUT is a partial merge through apply_set, reply = the full post-apply
//   document; a change is live once applied_ver >= the PUT reply's cfg_ver). GET /api =
//   self-description. /status = 1 Hz health blob. Plus /signal[?domain=time|?src=rx]
//   /constellation /presets /preset?op=save|load|del&name= /files /play /selftest,
//   POST /arb[?fmt=cf32&file_rate=]. The /set query route is GONE (clean break).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <cmath>
#include <cctype>
#include <ctime>
#include <algorithm>
#include <string>
#include <map>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <queue>
#include <chrono>
#include <vector>
#include <stdexcept>
#include <sched.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <librfnm/device.h>
#include <librfnm/rx_stream.h>
#include <librfnm/constants.h>
#include "vsg.h"
#include "vsg_modes.h"
#include "boardconf.h"
#include "ringinterp.h"
#include "qecmath.h"     // TX QEC one-shot measurement/descent math (shared with tests/test_qec)
#include "rfnm_json.h"   // apps/common: the fleet JSON parser (PUT /config documents)

#define VSGD_PORT 7682
#define BOARD_CONF "/rfnm/board.conf"
#define NBUF 128
#define USB_DIR "/mnt/usb"
#define PRESET_DIR "/rfnm/vsg/presets"
#define LAST_CFG "/rfnm/vsg/last.qs"
#define RING_MAX 134217728u	// 512 MB ring cap (complex samples)
#define CN_POOL_LEN 262144
#define CN_POOL_SEED 0xC0FFEEu
#define PN_POOL_LEN 65536	// K-C8 white pool: built in the pump thread on param change, keep it quick

// ------------------------------------------------------------------ config

struct vsg_cfg {
	int tx = 0;
	std::string mode = "cw";
	uint64_t rate = 61440000;	// manual DAC rate; consulted only when rate_auto == 0
	int rate_auto = 1;		// transparent rate: the daemon picks the DAC rate from the
					// signal's occupied bandwidth and LPF-interpolates narrow
					// waveforms up to it (the generator-vs-system rate divorce)
	int64_t freq = 2450000000;
	int power = -10;
	std::string txpath = "sma_a";
	double level_db = -6.0;		// peak level of the played waveform, dBFS (live)
	double offset_hz = 1e6;		// resolved LO-parking offset, Hz (see resolve_offset)
	int offset_auto = 1;		// 1 = auto LO parking (fc semantics); 0 = explicit offset (bench)

	std::string am_shape = "sine";
	double am_rate_hz = 1e3;
	double am_depth = 50.0;
	double fm_rate_hz = 1e3;
	double fm_dev_hz = 75e3;
	double pulse_w_us = 10.0;
	double pulse_p_us = 100.0;
	int mt_tones = 65;
	double mt_space_hz = 100e3;
	double sweep_span_hz = 10e6;
	double sweep_time_ms = 1.0;
	double awgn_bw_hz = 10e6;	// occupied noise bandwidth, Hz (was a fraction of rate pre-07-13)
	std::string constname = "qpsk";
	double alpha = 0.35;
	int span = 9;
	int sps = 4;			// manual-rate mode only; auto derives it from symrate
	double symrate = 1e6;		// digmod symbol rate, Hz (auto mode: the primary knob)
	double fsk_symrate = 1e6;	// fsk symbol rate, Hz (auto mode)
	double ofdm_bw_hz = 0;		// > 0: occupied OFDM bw owns nsc; 0 = nsc is the knob
	int diffenc = 0;
	int oqpsk = 0;
	int fsk_bps = 1;
	double fsk_h = 0.5;
	double fsk_bt = 0.3;
	int fsk_sps = 8;
	int ofdm_nfft = 1024;
	int ofdm_cp = 128;
	int ofdm_win = 32;
	int ofdm_nsc = 600;
	int ofdm_bps = 4;
	int ofdm_pilot = 8;
	int ble_ch = 37;			// advertising channel index: keys the WHITENING only (freq stays the user's)
	std::string ble_name = "RFNM VSG";	// Complete Local Name AD (<= 20 chars, sanitized at parse)
	int ble_interval_ms = 100;		// advertising interval, clamp 20..10240
	double arb_rate = 0;
	uint32_t seed = 0x1FF;

	// playback impairments (live, K-R9 / K-R8)
	double imp_iqgain = 0.0;	// IQ gain imbalance, dB
	double imp_iqphase = 0.0;	// IQ phase imbalance, deg
	int imp_dci = 0;		// DC offset, DAC counts
	int imp_dcq = 0;
	int imp_conj = 0;		// invert spectrum
	int cn_on = 0;			// additive channel noise
	double cn_db = 30.0;		// C/N in dB
	double pn_dbc = 0.0;		// K-C8 phase noise, integrated DSB power dBc (0 = off; clamp -80..-20)
	double pn_bw_hz = 10000.0;	// K-C8 single-pole bandwidth, clamp 100..1e6

	// RX monitor (concurrent TX+RX on this board, experimental)
	int monitor = 0;
	int mon_gain = 20;	// rides the LB PGA directly (driver chip-LB mapping): 20 -> +10 dB
	std::string mon_path = "loopback";

	// calibrated output: requested dBm at the SMA (NAN = dbm mode off). When set, the
	// daemon OWNS power+level_db (manual sets are re-resolved away on the next /set).
	double dbm = NAN;
};

static std::mutex g_mtx;

// ------------------------------------------------------------------ transparent rate plan
// The user's knobs are signal-domain (bandwidth, symbol rate); the DAC rate is picked from a
// hardware-proven ladder and narrow waveforms are rendered at a lower generator rate, then
// LPF-interpolated onto the ring (ringinterp.h). Rationale: the kernel's positional TX window
// is ~5 ms, so one 20480-sample buffer must stay under ~4 ms — DAC rates below ~12.5 MS/s can
// never place; rates in the ladder are hardware-proven for TX-only streaming.
struct vsg_rate_plan {
	uint64_t fs = 61440000;		// DAC rate
	double fs_int = 61440000;	// generator render rate = fs / (m1*m2)
	uint32_t m1 = 1, m2 = 1;	// ring LPF-interp factors (1 = none)
	uint32_t sps = 4;		// samples/symbol at fs_int (digmod/fsk)
	double sym_eff = 0;		// achieved symbol rate (digmod/fsk)
	double bw = 0;			// occupied-bw estimate, Hz
	char note[120] = {0};		// clamps/deviations ("" = clean)
};

// Ladder = ONLY plans the LA9310 TX path actually places (verified plan matrix): the kernel
// planner's ups0 pass-through leg drops every packet at ANY DCS, and unvalidated DCS clocks
// (160/180/192) drop everything even with the interpolator — healthy TX = dcs1 + ups>=1 at
// DCS 100.000 (user 25M) or 122.880 MHz (user 30.72M). 61.44M returns when the kernel gains
// the tx_dcs=0 + interp rung (proposed) or the ups0 leg is fixed.
// (50M dropped: pacer sag — now explained by the same ups0 conviction.)
static const uint64_t VSG_RATE_LADDER[] = { 25000000ull, 30720000ull };
#define VSG_RATE_MANUAL_MIN 12500000ull	// below this one tx buffer exceeds the positional window

// occupied-bandwidth estimate for the DAC-rate pick (Hz; 0 = negligible)
static double plan_occ_bw(const struct vsg_cfg &c) {
	if(c.mode == "am") {
		return 4.0 * c.am_rate_hz;
	}
	if(c.mode == "fm") {
		return 2.0 * (c.fm_dev_hz + c.fm_rate_hz);
	}
	if(c.mode == "pulse") {
		return c.pulse_w_us > 0.01 ? 20.0 / (c.pulse_w_us * 1e-6) : 0.0;	// ~10 sinc lobes each side
	}
	if(c.mode == "multitone") {
		return (c.mt_tones + 1) * c.mt_space_hz;
	}
	if(c.mode == "sweep") {
		return c.sweep_span_hz;
	}
	if(c.mode == "awgn") {
		return c.awgn_bw_hz;
	}
	if(c.mode == "digmod") {
		return c.symrate * (1.0 + c.alpha);
	}
	if(c.mode == "fsk") {
		return c.fsk_symrate * (1.0 + c.fsk_h * (double)((1 << c.fsk_bps) - 1)) + c.fsk_symrate;
	}
	if(c.mode == "ofdm") {
		return c.ofdm_bw_hz;	// 0 (nsc-driven) = fraction of fs, safe at any ladder rate
	}
	if(c.mode == "ble") {
		return 2e6;
	}
	if(c.mode == "arb") {
		return c.arb_rate;	// declared native rate ~ occupied span; 0 = raw playback
	}
	return 0.0;
}

// fc semantics + auto LO parking: cfg.freq is the CENTER
// OF THE EMITTED WAVEFORM (fc). The LO parks BELOW fc by the resolved offset so the
// LO leak, its DC neighborhood and the IQ image (at fc - 2*offset) all fall outside
// the occupied band. Rule: max(bw/2 + 1 MHz, 4 MHz) - the 4 MHz floor is the QEC
// measurement-geometry law; post-clamped into the plan passband. "offset":"auto"
// (default) applies the rule; a numeric offset overrides (bench door). The resolved
// value feeds EVERY consumer (rotator, LO tune, QEC bins, display centering) so the
// content always airs centered at fc: RF = (fc - offset) + offset.
static void resolve_offset_pre(struct vsg_cfg &c) {
	if(!c.offset_auto) {
		return;
	}
	double want = plan_occ_bw(c) / 2.0 + 1e6;
	if(want < 4e6) {
		want = 4e6;
	}
	c.offset_hz = want;
}
static void resolve_offset_post(struct vsg_cfg &c, const struct vsg_rate_plan &pl) {
	if(!c.offset_auto) {
		return;
	}
	double lim = (double)pl.fs * 0.46 - plan_occ_bw(c) / 2.0;
	if(c.offset_hz > lim) {
		c.offset_hz = lim > 0 ? lim : 0;
	}
}
static std::atomic<int> g_beat_bins{0};	// LO separation (offset - fs/32) in fine bins

static void resolve_plan(const struct vsg_cfg &c, struct vsg_rate_plan *p) {
	*p = vsg_rate_plan();
	p->bw = plan_occ_bw(c);
	int is_dig = (c.mode == "digmod");
	int is_fsk = (c.mode == "fsk");
	if(!c.rate_auto) {
		// manual rate = the pre-07-13 behavior, exactly (sps/fsk_sps are the knobs)
		p->fs = c.rate;
		p->fs_int = (double)c.rate;
		p->sps = is_fsk ? (uint32_t)c.fsk_sps : (uint32_t)c.sps;
		if(is_dig || is_fsk) {
			p->sym_eff = (double)p->fs / (double)p->sps;
		}
		return;
	}
	const size_t NL = sizeof(VSG_RATE_LADDER) / sizeof(VSG_RATE_LADDER[0]);
	// the signal (shifted by the live offset rotator) must fit the DAC passband with margin.
	// AWGN gets a tighter margin (brick-wall pool, no skirts): 20 MHz noise then stays on the
	// 25M plan — the live-noise pump (two passes/buffer) is CPU-bound at 61.44M (msps 42/61,
	// measured), while frac 0.8 at 25M is the long-proven config.
	double span_need = 2.0 * fabs(c.offset_hz) + (c.mode == "awgn" ? 1.05 : 1.25) * p->bw;
	if(is_dig || is_fsk) {
		double sym_req = is_dig ? c.symrate : c.fsk_symrate;
		double sym_min = (double)VSG_RATE_LADDER[0] / 512.0;	// ring-DDR cap: sps*m1*m2 <= 512
		double sym_max = (double)VSG_RATE_LADDER[NL - 1] / 2.0;
		if(sym_req < sym_min) {
			snprintf(p->note, sizeof(p->note), "symbol rate clamped to %.1f kHz (ring cap)", sym_min / 1e3);
			sym_req = sym_min;
		} else if(sym_req > sym_max) {
			snprintf(p->note, sizeof(p->note), "symbol rate clamped to %.2f MHz", sym_max / 1e6);
			sym_req = sym_max;
		}
		uint32_t sps_pref = is_dig ? 4 : 8;
		double best = 1e30;
		for(size_t li = 0; li < NL; li++) {
			double fs = (double)VSG_RATE_LADDER[li];
			if(fs < span_need && li + 1 < NL) {
				continue;
			}
			for(uint32_t sps = 2; sps <= 16; sps++) {
				// interp stages need transition room: signal edge <= 0.35 * fs_int
				if(p->bw / (2.0 * sym_req * sps) > 0.35 && fs / (sym_req * sps) > 1.5) {
					continue;
				}
				for(uint32_t m1 = 1; m1 <= 16; m1++) {
					for(uint32_t m2 = m1 > 1 ? m1 : 1; m2 <= 16; m2++) {
						uint32_t n = sps * m1 * m2;
						if(n > 512) {
							continue;
						}
						double eff = fs / (double)n;
						double err = fabs(eff - sym_req) / sym_req;
						if(err > 0.05) {
							continue;
						}
						// lexicographic-ish: exactness first, then small fs, sps near pref, small interp
						double score = err * 1e9 + (double)li * 1e3 + fabs((double)sps - (double)sps_pref) * 10.0 + (double)(m1 * m2);
						if(score < best) {
							best = score;
							p->fs = VSG_RATE_LADDER[li];
							p->sps = sps;
							p->m1 = m1;
							p->m2 = m2;
							p->sym_eff = eff;
						}
					}
				}
			}
		}
		if(best >= 1e30) {
			// nothing within 5%: take the closest achievable on the biggest rate
			p->fs = VSG_RATE_LADDER[NL - 1];
			uint32_t n = (uint32_t)llrint((double)p->fs / sym_req);
			n = n < 2 ? 2 : (n > 512 ? 512 : n);
			uint32_t bsps = 4, bm1 = 1, bm2 = 1;
			double berr = 1e30;
			for(uint32_t sps = 2; sps <= 16; sps++) {
				for(uint32_t m1 = 1; m1 <= 16; m1++) {
					for(uint32_t m2 = m1 > 1 ? m1 : 1; m2 <= 16; m2++) {
						double err = fabs((double)(sps * m1 * m2) - (double)n);
						if(sps * m1 * m2 <= 512 && err < berr) {
							berr = err;
							bsps = sps;
							bm1 = m1;
							bm2 = m2;
						}
					}
				}
			}
			p->sps = bsps;
			p->m1 = bm1;
			p->m2 = bm2;
			p->sym_eff = (double)p->fs / (double)(bsps * bm1 * bm2);
			snprintf(p->note, sizeof(p->note), "symbol rate quantized: %.4f MHz achieved", p->sym_eff / 1e6);
		}
		p->fs_int = (double)p->fs / (double)(p->m1 * p->m2);
		return;
	}
	// every other mode renders natively at the DAC rate: smallest ladder rate that fits
	p->fs = VSG_RATE_LADDER[NL - 1];
	for(size_t li = 0; li < NL; li++) {
		if((double)VSG_RATE_LADDER[li] >= span_need) {
			p->fs = VSG_RATE_LADDER[li];
			break;
		}
	}
	if((double)p->fs < span_need) {
		snprintf(p->note, sizeof(p->note), "signal wider than the DAC passband at %.2f MS/s", p->fs / 1e6);
	}
	// ARB with a declared rate must never play slowed down: resample UP only
	if(c.mode == "arb" && c.arb_rate > 0.5) {
		while(p->fs < (uint64_t)c.arb_rate) {
			int bumped = 0;
			for(size_t li = 0; li < NL; li++) {
				if(VSG_RATE_LADDER[li] > p->fs) {
					p->fs = VSG_RATE_LADDER[li];
					bumped = 1;
					break;
				}
			}
			if(!bumped) {
				snprintf(p->note, sizeof(p->note), "arb native rate %.2f MS/s exceeds the ladder", c.arb_rate / 1e6);
				break;
			}
		}
	}
	p->fs_int = (double)p->fs;
}

// ------------------------------------------------------------------ dbm pass-through
// On dBm-engine boards the DEVICE power knob IS requested
// dBm at the SMA (rfnm_lime loads the per-board per-state map and resolves internally;
// measured closure rms 0.37 dB). vsgd's old
// table resolver (vsg_cal_load/pw/resolve + /rfnm/vsg/calib_pwr.tbl) is REMOVED: the
// `dbm` key is now a plain alias that rounds into `power`; `level` stays user-owned
// (-6 dBFS = the calibration reference drive the dBm contract assumes). On legacy
// boards without a map the driver keeps raw-setting semantics - dbm there just sets
// that raw value (the advertised power_range tells the two apart).
static double g_dbm_achieved = NAN;          // under g_mtx; the forwarded power when dbm set
// device-advertised TX power contract (rfnm_api_tx_ch.power_range: dBm-engine boards say
// -50..+22, legacy boards their raw span) — read at device open, 0/0 until then; the GUI
// clamps its power field to this instead of hardcoding a range
static std::atomic<int> g_pwr_min{0}, g_pwr_max{0};

static struct vsg_cfg g_cfg;
static std::atomic<uint32_t> g_cfg_ver{1};
static std::atomic<bool> g_shutdown{false};

// board TX-path policy (/rfnm/board.conf, parsed once in main before any config restore).
// Fail-safe default until parsed: no TX. g_policy_err is the last policy rejection ("last_error"
// in /status), cleared by the next fully accepted /set; both strings live under g_mtx.
static enum vsg_tx_policy g_tx_policy = VSG_TXPOL_NONE;
static char g_board_name[64] = "unknown";
static std::string g_policy_err;

// ARB buffer: HTTP stages under g_mtx; the render thread references the live pointer inside
// ring bundles via shared ownership, so swaps can never free a buffer still being played.
static std::shared_ptr<std::vector<int16_t>> g_arb;
static uint32_t g_arb_ver = 0;

// engine status
static std::atomic<double> g_msps{0.0};
static std::atomic<uint32_t> g_pos_placed{0};	// kernel placement truth (the positional drop surface)
static std::atomic<uint32_t> g_pos_late{0};	// late + stale + misaligned, cumulative
static std::atomic<int> g_looped{0};
static std::atomic<int> g_rendering{0};
static std::atomic<int> g_ring_rms{0};	// dBFS*10 of the normalized ring
static std::atomic<int> g_ring_peak{0};
static std::atomic<int> g_ring_exact{0};
static std::atomic<uint32_t> g_applied_ver{0};
static std::atomic<uint64_t> g_bufs{0};
static std::atomic<uint64_t> g_stalls{0};
static std::atomic<int> g_running{0};
static std::atomic<uint32_t> g_heals{0};	// stream self-heal count (status "heals")

static std::mutex g_err_mtx;
static std::string g_err;

static void set_err(const std::string &e) {
	std::lock_guard<std::mutex> lk(g_err_mtx);
	g_err = e;
	if(!e.empty()) {
		fprintf(stderr, "vsgd: %s\n", e.c_str());
	}
}

static std::string get_err(void) {
	std::lock_guard<std::mutex> lk(g_err_mtx);
	return g_err;
}

// ------------------------------------------------------------------ previews

static std::mutex g_prev_mtx;
static std::vector<float> g_preview;		// TX baseband PSD, 512 bins, dB
static std::vector<float> g_preview_td;		// TX envelope, 1024 points, dBFS
static std::vector<float> g_preview_rx;		// RX monitor PSD, 512 bins, dB
static std::atomic<uint32_t> g_preview_ver{0};
static std::atomic<uint32_t> g_preview_rx_ver{0};
static std::atomic<uint64_t> g_preview_rate{0};

static std::mutex g_const_mtx;
static std::vector<float> g_const;		// normalized constellation points (i,q pairs)

// Empirically determined monitor spectral orientation (LO-line witness): 0 = natural
// (a +offset baseband line lands at a +offset fine bin), 1 = conjugate-flipped. The QEC run
// re-detects live from the tone (qec_flip_detect); the display fold needs it at compile time.
#define MON_SPECTRUM_CONJ 0


// averaged 4096-point Hann PSD of nsamp samples folded to 512 bins; slot selects tx/rx.
// The monitor (rx) fold compensates the declared RX LO shift (RX LO = TX freq − fs/MON_LO_DIV,
// see the RX-monitor bring-up block) by QEC_SHIFT_BINS fine bins so the display stays
// TX-centered, and un-mirrors when the stream is conjugate-flipped.
static void build_psd(const int16_t *samps, uint32_t nsamp, uint64_t rate, int rx_slot) {
	if(!samps || nsamp < 4096) {
		return;
	}
	std::vector<double> acc(4096);
	int nw = (nsamp >= 32 * 4096) ? 24 : (int)(nsamp / 4096);
	if(qec_spectrum(samps, nsamp, nw, acc.data())) {
		return;
	}
	std::lock_guard<std::mutex> lk(g_prev_mtx);
	std::vector<float> &slot = rx_slot ? g_preview_rx : g_preview;
	slot.resize(512);
	int beat = rx_slot ? g_beat_bins.load(std::memory_order_relaxed) : 0;	// (offset-fs/32) in fine bins
	for(int b = 0; b < 512; b++) {
		double p = 0.0;
		int blank = 0;
		for(int k = 0; k < 8; k++) {
			int r = b * 8 + k - 2048;	// display-relative fine offset, 0 = pane center (fc)
			int rr = rx_slot ? (MON_SPECTRUM_CONJ ? -r - QEC_SHIFT_BINS : r + QEC_SHIFT_BINS) : r;
			if(rx_slot && (rr > 2047 || rr < -2048)) {
				blank = 1;	// beyond the sampled band (an fs/32 sliver): blank, never wrap
				break;
			}
			int src = rr & 4095;
			if(rx_slot) {
				// ALWAYS-ON self-view mask (by design, no GUI knob): the fs/16
				// grid family + capture DC (static) and the LO-separation beat harmonics
				// k*(off-shift), |k| in 2..4 (dynamic; k=1 = the REAL leak, kept visible).
				int sb = ((src + 2048) & 4095) - 2048;
				int hit = ((src + 4) & 255) <= 8;
				if(!hit && beat > 16) {
					for(int m = 2; m <= 4 && !hit; m++) {
						int d1 = sb - m * beat, d2 = sb + m * beat;
						hit = (d1 >= -4 && d1 <= 4) || (d2 >= -4 && d2 <= 4);
					}
				}
				if(hit) {
					src = (src + 9) & 4095;	// nearest clean neighbor
				}
			}
			p += acc[src];
		}
		slot[b] = blank ? -120.0f : (float)(10.0 * log10(p / 8.0 + 1e-3) - 10.0 * log10(4096.0) - 90.3);
	}
	g_preview_rate = rate;
	if(rx_slot) {
		g_preview_rx_ver++;
	}
}

// TX preview = PSD + time-domain envelope (1024 buckets of peak |I/Q|, dBFS)
static void build_preview(const int16_t *samps, uint32_t nsamp, uint64_t rate) {
	if(!samps || nsamp < 4096) {
		return;
	}
	build_psd(samps, nsamp, rate, 0);
	std::vector<float> td(1024);
	uint32_t bucket = nsamp / 1024 ? nsamp / 1024 : 1;
	for(uint32_t b = 0; b < 1024; b++) {
		uint64_t start = (uint64_t)b * nsamp / 1024;
		uint64_t end = (uint64_t)(b + 1) * nsamp / 1024;
		if(end > nsamp) {
			end = nsamp;
		}
		int peak = 0;
		for(uint64_t i = start; i < end; i++) {
			int a = samps[2 * i];
			int q = samps[2 * i + 1];
			if(a < 0) {
				a = -a;
			}
			if(q < 0) {
				q = -q;
			}
			if(a > peak) {
				peak = a;
			}
			if(q > peak) {
				peak = q;
			}
		}
		td[b] = (float)(peak ? 20.0 * log10((double)peak / 32768.0) : -100.0);
	}
	(void)bucket;
	std::lock_guard<std::mutex> lk(g_prev_mtx);
	g_preview_td = std::move(td);
	g_preview_ver++;
}

// ------------------------------------------------------------------ generator wiring

static enum vsg_shape shape_from(const std::string &s) {
	if(s == "triangle") {
		return VSG_SHAPE_TRIANGLE;
	}
	if(s == "square") {
		return VSG_SHAPE_SQUARE;
	}
	if(s == "ramp") {
		return VSG_SHAPE_RAMP;
	}
	return VSG_SHAPE_SINE;
}

static int const_from(const std::string &c, struct vsg_modtable *mt, int16_t peak) {
	if(c == "bpsk") {
		return vsg_const_build(mt, VSG_CONST_PSK, 1, peak);
	}
	if(c == "qpsk") {
		return vsg_const_build(mt, VSG_CONST_PSK, 2, peak);
	}
	if(c == "psk8") {
		return vsg_const_build(mt, VSG_CONST_PSK, 3, peak);
	}
	if(c == "qam16") {
		return vsg_const_build(mt, VSG_CONST_QAM, 4, peak);
	}
	if(c == "qam32") {
		return vsg_const_build(mt, VSG_CONST_QAM, 5, peak);
	}
	if(c == "qam64") {
		return vsg_const_build(mt, VSG_CONST_QAM, 6, peak);
	}
	if(c == "qam128") {
		return vsg_const_build(mt, VSG_CONST_QAM, 7, peak);
	}
	if(c == "qam256") {
		return vsg_const_build(mt, VSG_CONST_QAM, 8, peak);
	}
	if(c == "ask4") {
		return vsg_const_build(mt, VSG_CONST_ASK, 2, peak);
	}
	return -1;
}

static uint32_t dphase_of(double hz, double fs) {
	return (uint32_t)(int64_t)llrint(hz / fs * 4294967296.0);
}

static void publish_const(const struct vsg_modtable *mt) {
	std::lock_guard<std::mutex> lk(g_const_mtx);
	g_const.resize(2 * mt->npoints);
	for(uint32_t i = 0; i < 2 * mt->npoints; i++) {
		g_const[i] = (float)mt->iq[i] / 32768.0f;
	}
}

static void clear_const(void) {
	std::lock_guard<std::mutex> lk(g_const_mtx);
	g_const.clear();
}

// build a generator from cfg; the waveform renders at a fixed internal reference (the ring is
// peak-normalized to full scale afterwards) — the user level lives in the K-R9 playback gain.
// Rendering happens at the PLAN's generator rate (fs_int); narrow digmod/fsk rings are then
// LPF-interpolated up to the DAC rate by render_bundle.
static int gen_build(struct vsg_gen *g, const struct vsg_cfg &c, const struct vsg_rate_plan &pl, std::shared_ptr<std::vector<int16_t>> arb_ref) {
	double fs = pl.fs_int;
	const int16_t REF = 23170;	// -3 dBFS internal reference (normalize handles the rest)

	if(c.mode == "cw") {
		clear_const();
		return vsg_gen_setup_cw(g, 0, REF);	// tone comes from the K-R9 rotator: any offset is live
	}
	if(c.mode == "am") {
		clear_const();
		int16_t depth = (int16_t)lrint(16384.0 * c.am_depth / 100.0);
		int16_t lv = (int16_t)lrint((double)REF / (1.0 + c.am_depth / 100.0));
		return vsg_gen_setup_am(g, shape_from(c.am_shape), dphase_of(c.am_rate_hz, fs), depth, lv);
	}
	if(c.mode == "fm") {
		clear_const();
		return vsg_gen_setup_fm(g, shape_from(c.am_shape), dphase_of(c.fm_rate_hz, fs), dphase_of(c.fm_dev_hz, fs), REF);
	}
	if(c.mode == "pulse") {
		clear_const();
		uint32_t w = (uint32_t)llrint(c.pulse_w_us * 1e-6 * fs);
		uint32_t p = (uint32_t)llrint(c.pulse_p_us * 1e-6 * fs);
		return vsg_gen_setup_pulse(g, w, p ? p : 1, REF);
	}
	if(c.mode == "multitone") {
		clear_const();
		// adaptive grid: keep the tone-spacing snap error under ~0.5% (fs/nfft <= space/200)
		uint32_t nfft = 4096;
		while(nfft < 65536 && fs / (double)nfft > c.mt_space_hz / 200.0) {
			nfft <<= 1;
		}
		uint32_t space = (uint32_t)llrint(c.mt_space_hz / (fs / (double)nfft));
		if(space < 1) {
			space = 1;
		}
		return vsg_gen_setup_multitone(g, nfft, (uint32_t)c.mt_tones, space, 1, c.seed, 32767);
	}
	if(c.mode == "sweep") {
		clear_const();
		return vsg_gen_setup_ramp_sweep(g, c.sweep_span_hz, c.sweep_time_ms * 1e-3, fs, REF);
	}
	if(c.mode == "awgn") {
		clear_const();
		// occupied bw is a Hz knob; the pool is band-limited as a fraction of the DAC rate
		double frac = c.awgn_bw_hz / fs;
		if(frac < 4.0 / (double)CN_POOL_LEN) {
			frac = 4.0 / (double)CN_POOL_LEN;
		}
		if(frac > 1.0) {
			frac = 1.0;
		}
		return vsg_gen_setup_awgn(g, CN_POOL_LEN, frac, c.seed, 32767);
	}
	if(c.mode == "digmod") {
		struct vsg_modtable mt;
		if(const_from(c.constname, &mt, REF)) {
			return -1;
		}
		mt.diff_add = c.diffenc ? 1 : 0;
		publish_const(&mt);
		return vsg_gen_setup_digmod(g, &mt, VSG_PULSE_RRC, c.alpha, (uint32_t)c.span, pl.sps, c.oqpsk ? 1 : 0, 15, c.seed);
	}
	if(c.mode == "fsk") {
		clear_const();
		enum vsg_pulse p = (c.fsk_bt > 0.0) ? VSG_PULSE_GAUSSIAN : VSG_PULSE_RECT;
		double par = (c.fsk_bt > 0.0) ? c.fsk_bt : 0.0;
		uint32_t sp = (c.fsk_bt > 0.0) ? 4 : 1;
		return vsg_gen_setup_fsk(g, (uint32_t)c.fsk_bps, (uint32_t)lrint(c.fsk_h * 1000.0), pl.sps, p, par, sp, 15, c.seed, REF);
	}
	if(c.mode == "ble") {
		// K-S8 advertising beacon; ble_ch keys the whitening only, the carrier stays at c.freq
		// (the GUI maps 37/38/39 -> 2402/2426/2480 MHz on its side)
		clear_const();
		return vsg_gen_setup_ble(g, fs, (uint32_t)c.ble_ch, c.ble_name.c_str(), (uint32_t)c.ble_interval_ms, REF);
	}
	if(c.mode == "ofdm") {
		uint32_t l2 = 0;
		while((1u << l2) < (uint32_t)c.ofdm_nfft) {
			l2++;
		}
		// bandwidth knob: nsc derived from the occupied bw at the resolved subcarrier spacing
		uint32_t nsc = (uint32_t)c.ofdm_nsc;
		if(c.ofdm_bw_hz > 0.0) {
			double scs = fs / (double)(1u << l2);
			int32_t want = (int32_t)llrint(c.ofdm_bw_hz / scs);
			int32_t cap = (int32_t)((1u << l2) - (1u << l2) / 8);
			nsc = (uint32_t)(want < 12 ? 12 : (want > cap ? cap : want));
		}
		int r = vsg_gen_setup_ofdm(g, l2, (uint32_t)c.ofdm_cp, (uint32_t)c.ofdm_win, nsc, (uint32_t)c.ofdm_bps,
					(uint32_t)c.ofdm_pilot, c.seed, REF);
		if(r == 0) {
			publish_const(&g->mt);
		}
		return r;
	}
	if(c.mode == "arb") {
		clear_const();
		if(!arb_ref || arb_ref->empty()) {
			return -1;
		}
		return vsg_gen_setup_arb(g, arb_ref->data(), (uint32_t)(arb_ref->size() / 2));
	}
	return -1;
}

static int16_t *arb_resample(const int16_t *in, uint32_t inlen, double in_rate, double out_rate, uint32_t *outlen) {
	uint64_t ratio = (uint64_t)llrint(in_rate / out_rate * 4294967296.0);
	uint64_t cap64 = (uint64_t)((double)inlen * out_rate / in_rate) + 16;
	uint32_t cap = (cap64 > RING_MAX) ? RING_MAX : (uint32_t)cap64;
	int16_t *out = (int16_t *)malloc((size_t)cap * 4);
	if(!out) {
		return nullptr;
	}
	struct vsg_farrow fw;
	vsg_farrow_init(&fw);
	uint32_t got = 0;
	uint32_t pos = 0;
	while(pos < inlen && got < cap) {
		uint32_t chunk = inlen - pos;
		if(chunk > 1048576) {
			chunk = 1048576;
		}
		got += vsg_resamp_farrow(&fw, in + (size_t)pos * 2, chunk, out + (size_t)got * 2, cap - got, ratio);
		pos += chunk;
	}
	*outlen = got;
	return out;
}

// ------------------------------------------------------------------ ring bundles + render thread

// everything the pump needs to play one waveform; ownership via shared_ptr so an in-flight swap
// can never free memory still being read
struct ring_bundle {
	uint32_t cfg_ver = 0;		// config generation this bundle realizes
	uint64_t rate = 0;
	std::shared_ptr<std::vector<int16_t>> buf;	// owned ring storage (or ARB reference)
	const int16_t *ring = nullptr;
	uint32_t ring_len = 0;
	uint32_t period = 0;		// K-R9 loop period incl. zero pad (BLE interval gap); 0 = ring_len
	int live_noise = 0;		// AWGN: ring is a K-C4 pool played through K-R8
	uint32_t noise_seed = 0;
	int exact = 0;
	double seam_cycles = 0.0;
	int rms_ddb = 0;		// ring rms, dBFS*10 (post-normalize)
	int peak = 0;
	// C/N pool (built when cn_on; shared across bundles at the same rate/seed)
	std::shared_ptr<std::vector<int16_t>> cn_pool;
};

static std::mutex g_ring_mtx;
static std::shared_ptr<ring_bundle> g_ring_next;	// published by the render thread
static std::condition_variable g_render_cv;
static std::mutex g_render_mtx;
static uint32_t g_render_req = 0;	// cfg_ver to render (0 = idle)
static int g_render_preview_only = 0;

static std::shared_ptr<std::vector<int16_t>> g_cn_pool_cache;
static uint64_t g_cn_pool_rate = 0;

// render the waveform for cfg into a bundle: seamless ring (or live-noise pool), normalized to
// full-scale peak, preview built. Returns nullptr + err on failure.
static std::shared_ptr<ring_bundle> render_bundle(const struct vsg_cfg &c, uint32_t ver) {
	auto rb = std::make_shared<ring_bundle>();
	rb->cfg_ver = ver;
	struct vsg_rate_plan pl;
	{
		// plan span must see the auto-parked offset (c is const here; the resolved
		// value itself is published by the TX loop, not this render path)
		struct vsg_cfg co = c;
		resolve_offset_pre(co);
		resolve_plan(co, &pl);
	}
	rb->rate = pl.fs;
	if(pl.m1 * pl.m2 > 1 || pl.note[0]) {
		fprintf(stderr, "vsgd: rate plan: mode %s bw %.3f MHz -> DAC %.2f MS/s, render %.3f MS/s, interp x%u%s%s\n",
				c.mode.c_str(), pl.bw / 1e6, pl.fs / 1e6, pl.fs_int / 1e6, pl.m1 * pl.m2,
				pl.note[0] ? " - " : "", pl.note);
	}

	std::shared_ptr<std::vector<int16_t>> arb_ref;
	{
		std::lock_guard<std::mutex> lk(g_mtx);
		arb_ref = g_arb;
	}

	struct vsg_gen gen;
	memset(&gen, 0, sizeof(gen));

	// ARB with a declared native rate: one-shot Farrow conversion becomes the ring itself
	if(c.mode == "arb" && arb_ref && c.arb_rate > 0.5 && fabs(c.arb_rate - (double)pl.fs) > 1.0) {
		uint32_t rlen = 0;
		int16_t *rs = arb_resample(arb_ref->data(), (uint32_t)(arb_ref->size() / 2), c.arb_rate, (double)pl.fs, &rlen);
		if(!rs || !rlen) {
			free(rs);
			set_err("arb resample failed");
			return nullptr;
		}
		rb->buf = std::make_shared<std::vector<int16_t>>(rs, rs + (size_t)rlen * 2);
		free(rs);
		rb->ring = rb->buf->data();
		rb->ring_len = rlen;
		rb->exact = 0;
		clear_const();
	} else {
		if(gen_build(&gen, c, pl, arb_ref)) {
			set_err("generator setup failed (mode " + c.mode + ")");
			return nullptr;
		}
		struct vsg_ring_spec spec;
		if(vsg_gen_ring_spec(&gen, pl.fs_int, RING_MAX, &spec)) {
			vsg_gen_free(&gen);
			set_err("ring planning failed");
			return nullptr;
		}
		rb->exact = spec.exact;
		rb->seam_cycles = spec.seam_cycles;
		rb->period = spec.period;
		if(spec.len == 0) {
			// live-noise mode: keep the pool, play through K-R8 in the pump
			rb->buf = std::make_shared<std::vector<int16_t>>(gen.ring, gen.ring + (size_t)gen.ring_len * 2);
			rb->ring = rb->buf->data();
			rb->ring_len = gen.ring_len;
			rb->live_noise = 1;
			rb->noise_seed = c.seed + 1;
			vsg_gen_free(&gen);
		} else if(c.mode == "arb") {
			rb->buf = arb_ref;	// share, don't copy: uploads stage a NEW vector
			rb->ring = rb->buf->data();
			rb->ring_len = (uint32_t)(rb->buf->size() / 2);
			vsg_gen_free(&gen);
		} else {
			auto buf = std::make_shared<std::vector<int16_t>>();
			buf->resize((size_t)(spec.warmup + spec.len) * 2);
			uint32_t sps_sym = (c.mode == "ofdm") ? (gen.oasm.cp_len + gen.nfft) : 0;
			uint32_t nsym_tot = sps_sym ? spec.len / sps_sym : 0;
			if(c.mode == "ofdm" && spec.exact && nsym_tot >= 8 && spec.warmup == sps_sym) {
				// two-core OFDM render: symbols are independent once the PN offset and the BFP
				// normalization exponent are fixed; vsg_gen_ofdm_seek is proven bit-exact vs a
				// straight render in the qemu suite. Halves the slowest ring build.
				vsg_gen_run(&gen, buf->data(), sps_sym);	// warmup symbol pins norm_exp
				int norm = gen.oasm.norm_exp;
				uint32_t h1 = nsym_tot / 2;
				std::thread half2([&]() {
					struct vsg_gen g2;
					memset(&g2, 0, sizeof(g2));
					if(gen_build(&g2, c, pl, nullptr) == 0) {
						if(vsg_gen_ofdm_seek(&g2, 1 + h1, norm) == 0) {
							vsg_gen_run(&g2, buf->data() + (size_t)(spec.warmup + h1 * sps_sym) * 2, (nsym_tot - h1) * sps_sym);
						}
						vsg_gen_free(&g2);
					}
				});
				vsg_gen_run(&gen, buf->data() + (size_t)spec.warmup * 2, h1 * sps_sym);
				half2.join();
			} else {
				for(uint32_t off = 0; off < spec.warmup + spec.len; off += 1048576) {
					uint32_t take = std::min(1048576u, spec.warmup + spec.len - off);
					vsg_gen_run(&gen, buf->data() + (size_t)off * 2, take);
				}
			}
			vsg_gen_free(&gen);
			if(spec.warmup) {
				memmove(buf->data(), buf->data() + (size_t)spec.warmup * 2, (size_t)spec.len * 2 * 2);
			}
			buf->resize((size_t)spec.len * 2);
			rb->buf = buf;
			rb->ring = buf->data();
			rb->ring_len = spec.len;
		}
	}

	// transparent rate: LPF-interpolate a narrow ring up to the DAC rate (digmod/fsk plans).
	// BLE never interps (period-pad semantics) and live-noise pools band-limit natively.
	if(!rb->live_noise && rb->ring_len && pl.m1 * pl.m2 > 1 && rb->buf && (!rb->period || rb->period == rb->ring_len)) {
		uint32_t nlen = rb->ring_len;
		if(vsg_ring_interp(*rb->buf, nlen, pl.m1, pl.m2)) {
			set_err("ring interpolation failed");
			return nullptr;
		}
		rb->ring = rb->buf->data();
		rb->ring_len = nlen;
		rb->period = 0;
	}

	// normalize the ring peak to full scale so the playback gain IS the user level (peak dBFS).
	// ARB is exempt: user samples play as uploaded (level still scales them).
	if(!rb->live_noise && c.mode != "arb" && rb->ring_len) {
		int16_t *w = rb->buf->data();
		uint32_t scan = rb->ring_len > 4194304 ? 4194304 : rb->ring_len;
		int16_t pk = vsg_vmax_abs(w, 2 * scan);
		if(pk > 16 && pk < 32700) {
			int32_t g_q15 = (int32_t)((32767ll << 15) / pk);
			// vscale is gain <= 1; do the boost manually (exact round-half-up + sat)
			for(size_t i = 0; i < rb->buf->size(); i++) {
				int32_t v = (int32_t)(((int64_t)w[i] * g_q15 + 16384) >> 15);
				w[i] = (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
			}
		}
	}

	// stats + preview
	if(rb->ring_len) {
		const int16_t *r = rb->ring;
		uint64_t ps = 0;
		uint32_t n = rb->ring_len > 2097152 ? 2097152 : rb->ring_len;
		for(uint32_t i = 0; i < 2 * n; i += 7) {
			ps += (uint64_t)((int64_t)r[i] * r[i]);
		}
		double rms = sqrt((double)ps / (2.0 * n / 7.0));
		rb->rms_ddb = (int)lrint(200.0 * log10(rms / 32768.0 + 1e-9));
		rb->peak = vsg_vmax_abs((int16_t *)r, 2 * n);
		build_preview(r, rb->ring_len, pl.fs);
	}

	// C/N pool on demand (rate-keyed cache; bandwidth = full span)
	if(c.cn_on) {
		if(!g_cn_pool_cache || g_cn_pool_rate != pl.fs) {
			auto p = std::make_shared<std::vector<int16_t>>();
			p->resize((size_t)CN_POOL_LEN * 2);
			if(vsg_gauss_pool_build(p->data(), CN_POOL_LEN, 1.0, CN_POOL_SEED) == 0) {
				g_cn_pool_cache = p;
				g_cn_pool_rate = pl.fs;
			}
		}
		rb->cn_pool = g_cn_pool_cache;
	}
	return rb;
}

static void render_thread(void) {
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(1, &set);
	sched_setaffinity(0, sizeof(set), &set);
	vsg_init();

	while(!g_shutdown) {
		uint32_t req = 0;
		int preview_only = 0;
		{
			std::unique_lock<std::mutex> lk(g_render_mtx);
			g_render_cv.wait_for(lk, std::chrono::milliseconds(200), [] { return g_render_req != 0 || g_shutdown.load(); });
			if(g_shutdown) {
				return;
			}
			req = g_render_req;
			preview_only = g_render_preview_only;
			g_render_req = 0;
		}
		if(!req) {
			continue;
		}
		// drain to the FRESHEST config instead of dropping superseded requests: the pump only
		// re-requests when the wave-sig changes, so a request raced by a sig-neutral /set
		// (offset, level, tx) would otherwise never be re-issued and the pump starves waiting
		// for a bundle — dead TX until the next waveform change (observed: every offset
		// step after a freq reset left the engine silent for minutes)
		struct vsg_cfg c;
		{
			std::lock_guard<std::mutex> lk(g_mtx);
			c = g_cfg;
			req = g_cfg_ver.load();
		}
		g_rendering = 1;
		auto rb = render_bundle(c, req);
		g_rendering = 0;
		if(rb && !preview_only) {
			std::lock_guard<std::mutex> lk(g_ring_mtx);
			g_ring_next = rb;
		}
	}
}

static void request_render(uint32_t ver, int preview_only) {
	std::lock_guard<std::mutex> lk(g_render_mtx);
	g_render_req = ver;
	g_render_preview_only = preview_only;
	g_render_cv.notify_one();
}

// ------------------------------------------------------------------ playback parameter block

struct pb_params {
	int16_t gain_q15;
	uint32_t rot_dphase;
	uint32_t conj;
	int16_t m_q14[4];
	int16_t dc_i, dc_q;
	int16_t cn_gain_q15;	// 0 = off
};

// derive the live K-R9/K-R8 parameters from cfg + the playing bundle (fs = the DAC rate)
static void pb_derive(const struct vsg_cfg &c, uint64_t fs, const ring_bundle *rb, struct pb_params *p) {
	double lvl = c.level_db;
	double g;
	if(rb && rb->live_noise) {
		g = 32767.0 * pow(10.0, (lvl + 12.0) / 20.0);	// pool rms is -12 dBFS: level = rms dBFS
	} else {
		g = 32767.0 * pow(10.0, lvl / 20.0);		// ring peak is 0 dBFS: level = peak dBFS
	}
	p->gain_q15 = (int16_t)(g > 32767.0 ? 32767 : (g < 1.0 ? 1 : lrint(g)));
	p->rot_dphase = dphase_of(c.offset_hz, (double)fs);
	p->conj = c.imp_conj ? 1 : 0;
	if(c.imp_iqgain == 0.0 && c.imp_iqphase == 0.0) {
		p->m_q14[0] = 16384;	// exact identity: K-R9 bypasses the matrix
		p->m_q14[1] = 0;
		p->m_q14[2] = 0;
		p->m_q14[3] = 16384;
	} else {
		double gi = pow(10.0, c.imp_iqgain / 40.0);
		double gq = pow(10.0, -c.imp_iqgain / 40.0);
		double th = c.imp_iqphase * M_PI / 180.0 / 2.0;
		p->m_q14[0] = (int16_t)lrint(16384.0 * gi * cos(th));
		p->m_q14[1] = (int16_t)lrint(16384.0 * gi * sin(th));
		p->m_q14[2] = (int16_t)lrint(16384.0 * gq * sin(th));
		p->m_q14[3] = (int16_t)lrint(16384.0 * gq * cos(th));
	}
	p->dc_i = (int16_t)c.imp_dci;
	p->dc_q = (int16_t)c.imp_dcq;
	p->cn_gain_q15 = 0;
	if(c.cn_on && rb && rb->cn_pool) {
		// signal rms dBFS = ring rms (peak-normalized) + level; noise pool rms = -12 dBFS
		double sig_rms = (double)((rb->live_noise ? -120 : rb->rms_ddb)) / 10.0 + lvl;
		double ng = 32767.0 * pow(10.0, (sig_rms - c.cn_db + 12.0) / 20.0);
		p->cn_gain_q15 = (int16_t)(ng > 32767.0 ? 32767 : (ng < 0.0 ? 0 : lrint(ng)));
	}
}

// ------------------------------------------------------------------ record (USB)
// (the old private rfnm-spectrum stop/restore handoff is gone: the appd v3 radio lease owns
// app transitions and stops rfnm-spectrum before starting rfnm-vsg)

static int usb_ok(uint64_t *free_bytes) {
	struct statvfs sv;
	if(statvfs(USB_DIR, &sv)) {
		return 0;
	}
	if(free_bytes) {
		*free_bytes = (uint64_t)sv.f_bavail * sv.f_frsize;
	}
	return (uint64_t)sv.f_blocks * sv.f_frsize > (16ull << 30);
}

// ------------------------------------------------------------------ RX monitor (experimental)

static std::atomic<int> g_mon_active{0};	// engine-owned: monitor thread running
static std::atomic<int> g_mon_stop{0};
// duplex-qualification counters: capture integrity surfaced in /status
static std::atomic<uint64_t> g_mon_reads{0}, g_mon_timeouts{0}, g_mon_samples{0}, g_mon_sentinels{0}, g_mon_frames{0}, g_mon_gaps{0};
// stream-health verdict: a broken RX stream gaps on EVERY buffer, so no
// accumulation window ever completes and the monitor silently publishes nothing. 256 consecutive
// gapped reads without one completed window (~0.3 s at 25M) = definitively sick, said out loud.
static std::atomic<int> g_mon_sick{0};

// QEC snapshot hatch: while g_qsnap_want, the monitor publishes full accumulations for the
// QEC thread (rate-limited to one 1 MB copy per >= 15 ms so the drain core stays fed)
static std::mutex g_qsnap_mtx;
static std::vector<int16_t> g_qsnap;
static std::atomic<uint32_t> g_qsnap_seq{0};
static std::atomic<int> g_qsnap_want{0};

// reads the concurrent RX stream and publishes the RX-side PSD; runs only while TX streams.
// dev is owned by tx_thread; the monitor must exit (joined) before any device teardown.
// Which rates can run duplex is the DRIVER's knowledge (DCS planner + VSPA registry caps),
// not ours: the bring-up TRIES the duplex apply and falls back to TX-only on refusal.
// The denial is remembered per (rate, config version): it stops a rebuild loop for THIS
// config, and any user config change retries duplex once (priced like any session event).
static std::atomic<uint64_t> g_mon_denied_fs{0};
static std::atomic<uint32_t> g_mon_denied_ver{0};
static int mon_denied(uint64_t fs) {
	return fs == g_mon_denied_fs.load() && g_cfg_ver.load() == g_mon_denied_ver.load();
}

static void monitor_body(rfnm::device *dev, uint64_t rate, int64_t freq, int gain, std::string path) {
	(void)freq; (void)gain; (void)path;
	{
		// keep the monitor off the tx pump's core (tx_thread pins CPU 2)
		cpu_set_t mset;
		CPU_ZERO(&mset);
		CPU_SET(3, &mset);
		sched_setaffinity(0, sizeof(mset), &mset);
	}
	try {
		// single-client composition rule: the RX lane was
		// DECLARED in the session's bring-up apply (one stream word, armed once) -
		// the monitor NEVER applies; it only reads. A mid-flight apply here caused a
		// heal loop (any stream-word change re-anchors the live TX for seconds).
		auto ch = dev->rx_ch_helper(0);
		rfnm_api_failcode err;
		std::unique_ptr<rfnm::rx_stream> st(dev->rx_stream_create(ch.mask));
		st->set_auto_dc_offset(true);
		if((err = st->start())) {
			throw std::runtime_error("monitor stream start failed");
		}
		// CONTINUOUS drain (P0 finding 2026-07-22): the old 262k-burst + 400 ms sleep
		// pattern drained in bursts and multiplied the TX placement-freeze rate x5;
		// draining steadily and rate-limiting only the PSD build keeps the fw fed.
		std::vector<int16_t> acc(2 * 262144);
		std::vector<int16_t> chunk(1 << 16);
		void *b[1] = { chunk.data() };
		size_t er;
		uint64_t ts;
		uint32_t got = 0;
		uint32_t gap_streak = 0;
		uint64_t ts_next = 0;
		auto last_psd = std::chrono::steady_clock::now();
		auto last_snap = last_psd;
		g_mon_sick = 0;
		while(!g_mon_stop && !g_shutdown) {
			size_t w = chunk.size() / 2;
			if(w > 262144 - got) {
				w = 262144 - got;
			}
			if(st->read(b, w, er, ts, 100000) == RFNM_API_OK && er > 0) {
				g_mon_reads++;
				g_mon_samples += er;
				if(ts_next && (uint64_t)llabs((int64_t)(ts - ts_next)) > 1500000000ull / rate) {
					// stream gap (drop/heal/re-arm; timestamps are NANOSECONDS, tolerance
					// ~1.5 samples for tick rounding): appending across it would put a
					// phase seam INSIDE the FFT windows - the observed intermittent
					// skirts on the tone. Restart the accumulation: the PSD and qsnap
					// only ever see one contiguous run.
					got = 0;
					g_mon_gaps++;
					if(++gap_streak == 256) {
						g_mon_sick = 1;
						fprintf(stderr, "vsgd: monitor: no contiguous window in 256 consecutive reads - RX stream broken (a reload of the kernel modules with consumers stopped heals this)\n");
					}
				}
				ts_next = ts + (uint64_t)llround((double)er * 1e9 / (double)rate);
				for(size_t k = 0; k < er; k++) {
					if(chunk[2 * k] == -32768 || chunk[2 * k + 1] == -32768) {
						g_mon_sentinels++;
					}
				}
				memcpy(acc.data() + (size_t)got * 2, chunk.data(), er * 4);
				got += (uint32_t)er;
			} else {
				g_mon_timeouts++;
			}
			if(got >= 262144) {
				gap_streak = 0;
				g_mon_sick = 0;
				auto now = std::chrono::steady_clock::now();
				if(g_qsnap_want.load() && now - last_snap > std::chrono::milliseconds(15)) {
					std::lock_guard<std::mutex> lk(g_qsnap_mtx);
					g_qsnap.assign(acc.begin(), acc.begin() + (size_t)got * 2);
					g_qsnap_seq++;
					last_snap = now;
				}
				if(now - last_psd > std::chrono::milliseconds(400)) {
					build_psd(acc.data(), got, rate, 1);
					g_mon_frames++;
					last_psd = now;
				}
				got = 0;
			}
		}
		st->stop();
	} catch(const std::exception &e) {
		set_err(std::string("monitor: ") + e.what());
	}
	g_mon_active = 0;
}

// ------------------------------------------------------------------ TX QEC engine
// Owner ruling 2026-07-23: QEC is AUTONOMOUS. A supervisor loop inside vsgd converges the TX
// LO-leak trims (imp_dci/dcq) and the TX image trims (imp_iqgain/iqphase) from the internal
// monitor's own RX accumulations — the same data the live RX pane folds, never an external
// sensor — and keeps them converged: it re-nulls when the operating point moves and tracks
// drift while TX runs. Nothing here touches the emission except the trim knobs themselves
// (live K-R9 playback params; the single-client stream contract holds throughout), and the
// loop NEVER reparks the user's offset — bad measurement geometry blocks with a reason
// instead. POST /qec = force a from-zero re-converge now (bench/GUI nicety, never required).
//
// Convergence = analytic paraboloid jump from zero + short fine descent (qec_null2d): the
// 07-22 one-shot stalled at -19.5 dBc because it descended FROM the standing trims with a
// schedule whose total reach (~1k DAC counts) could not span an operating-point move. The
// jump is start-independent by construction; from-zero makes every converge reproducible.

static bool apply_set(const std::map<std::string, std::string> &kv);

static std::mutex g_qec_mtx;
static struct qec_state {
	int state = 0;		// 0 waiting (no TX/monitor), 1 converging, 2 tracking, 3 blocked (why)
	char why[160] = {0};
	double tone_db = 0;	// reference level, monitor scale (context for the dBc numbers)
	double floor_dbc = 0;	// measurement floor vs reference (how deep the nulls CAN read)
	double lo_before = 0, lo_after = 0;	// LO leak, dBc, last converge
	double img_before = 0, img_after = 0;	// image, dBc, last converge
	double lo_now = 0, img_now = 0;	// latest tracked levels (dBc), refreshed every track tick
	int lo_skipped = 0;	// leg not measurable at this geometry / already under the floor
	int img_skipped = 0;
	int flip = 0;
	int dci = 0, dcq = 0;
	double iqgain = 0, iqphase = 0;
	int runs = 0;		// converges since daemon start
	time_t at = 0;		// last converge end
	time_t track_at = 0;	// last track measurement
} g_qec;
static std::atomic<int> g_qec_force{0};	// POST /qec: converge NOW, from zero
static std::atomic<int> g_qec_meas{0};	// a measurement burst holds the qsnap hatch open

static void qec_set_state(int state, const char *why) {
	std::lock_guard<std::mutex> lk(g_qec_mtx);
	if(g_qec.state != state || strcmp(g_qec.why, why ? why : "")) {
		fprintf(stderr, "vsgd: qec %s%s%s\n",
				state == 0 ? "waiting" : (state == 1 ? "converging" : (state == 2 ? "tracking" : "blocked")),
				why && why[0] ? ": " : "", why ? why : "");
	}
	g_qec.state = state;
	snprintf(g_qec.why, sizeof(g_qec.why), "%s", why ? why : "");
}

// operating-point signature: the fields the trims are FOR. imp_* excluded (the loop's own
// writes must not read as staleness), mode excluded (the trims are waveform-independent:
// LO leak is the carrier, the image correction is one complex scalar), mon_gain excluded
// (dBc is a ratio). freq/offset/fs/power/dbm/txpath each move the analog operating point —
// per-state trims because additivity fails across states (measured law).
static std::string qec_sig(const struct vsg_cfg &c, const struct vsg_rate_plan &pl) {
	char b[160];
	snprintf(b, sizeof(b), "%lld|%.0f|%llu|%d|%.1f|%s", (long long)c.freq, c.offset_hz,
			(unsigned long long)pl.fs, c.power, std::isnan(c.dbm) ? -999.0 : c.dbm, c.txpath.c_str());
	return b;
}

// measurement geometry at an operating point. Layout (RX LO = fc - fs/32): waveform
// center at +shift, TX LO leak at shift-off, image at shift-2*off (all pre-flip). A leg is
// measurable only when its line lands inside the usable band (|f| < 0.42*fs, clear of the
// filter rolloff) and the lines are spaced >= ~3.5 MHz (the tone's own pedestal masquerades
// as LO/image closer in — measurement law; offset auto's 4 MHz floor guarantees
// this, a user-forced small offset blocks instead of getting silently reparked).
struct qec_geom {
	double fs, off, shift;
	int b_tone, b_lo, b_img;
	int ref_half;		// reference window half-width, fine bins (cw: 2; wideband: bw/2)
	int cw, lo_ok, img_ok;
	char why[96];
};

static int qec_resolve_geom(const struct vsg_cfg &c, const struct vsg_rate_plan &pl, int flip, struct qec_geom *g) {
	g->fs = (double)pl.fs;
	g->off = c.offset_hz;
	g->shift = g->fs / MON_LO_DIV;
	g->cw = (c.mode == "cw");
	g->why[0] = 0;
	double sgn = flip ? -1.0 : 1.0;
	g->b_tone = qec_bin_of(sgn * g->shift, g->fs);
	g->b_lo = qec_bin_of(sgn * (g->shift - g->off), g->fs);
	g->b_img = qec_bin_of(sgn * (g->shift - 2.0 * g->off), g->fs);
	g->ref_half = 2;
	if(!g->cw) {
		int h = (int)ceil(pl.bw * 0.5 / g->fs * QEC_NFFT) + 2;
		g->ref_half = h < 2 ? 2 : (h > QEC_NFFT / 8 ? QEC_NFFT / 8 : h);
	}
	if(fabs(g->off) < 3.5e6) {
		g->lo_ok = g->img_ok = 0;
		snprintf(g->why, sizeof(g->why), "offset %.1f MHz too small for QEC geometry (needs >= 3.5; use offset auto)", g->off / 1e6);
		return -1;
	}
	g->lo_ok = fabs(g->shift - g->off) < 0.42 * g->fs;
	g->img_ok = g->cw && fabs(g->shift - 2.0 * g->off) < 0.42 * g->fs;
	if(!g->lo_ok) {
		snprintf(g->why, sizeof(g->why), "LO line outside the usable band at this offset/fs");
		return -1;
	}
	return 0;
}

static int qec_fresh_spectrum(std::vector<int16_t> &snap, std::vector<double> &acc, int nw) {
	uint32_t s0 = g_qsnap_seq.load();
	for(int i = 0; i < 700 && g_qsnap_seq.load() < s0 + 2; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	if(g_qsnap_seq.load() < s0 + 2) {
		return -1;
	}
	{
		std::lock_guard<std::mutex> lk(g_qsnap_mtx);
		snap = g_qsnap;
	}
	return qec_spectrum(snap.data(), (uint32_t)(snap.size() / 2), nw, acc.data());
}

// one convergence pass at the given operating point. from_zero resets the trims first —
// stale starts are the stall class; the brief leak pop while converging IS the calibration.
// A tracking refine (from_zero=0) starts from the standing trims so the emission never pops.
// Returns 0 converged, -1 measurement lost / operating point moved (caller backs off and
// reassesses), -2 geometry unmeasurable (caller blocks with g->why).
static int qec_converge(const struct vsg_cfg &c0, const struct vsg_rate_plan &pl, const std::string &sig, int from_zero, std::string &why) {
	struct qec_geom g;
	// flip: empirical from the tone in cw (guards stream-orientation regressions); the
	// compile-time stream constant for wideband modes where there is no line to test
	int flip = MON_SPECTRUM_CONJ;
	if(qec_resolve_geom(c0, pl, flip, &g)) {
		why = g.why;
		return -2;
	}
	int cur_dci, cur_dcq;
	double cur_g, cur_p;
	int orig_dci, orig_dcq;
	double orig_g, orig_p;
	{
		// from-zero resets BEFORE the baseline spectrum: every before/after and every skip
		// decision then describes one consistent state (the raw plant impairments). Deciding
		// skips from a pre-reset spectrum once left a wiped image leg unnulled ("already
		// under floor" was true only under the trims the reset had just removed).
		std::lock_guard<std::mutex> lk(g_mtx);
		orig_dci = g_cfg.imp_dci;
		orig_dcq = g_cfg.imp_dcq;
		orig_g = g_cfg.imp_iqgain;
		orig_p = g_cfg.imp_iqphase;
		if(from_zero) {
			g_cfg.imp_dci = g_cfg.imp_dcq = 0;
			g_cfg.imp_iqgain = g_cfg.imp_iqphase = 0.0;
			g_cfg_ver++;
		}
		cur_dci = g_cfg.imp_dci;
		cur_dcq = g_cfg.imp_dcq;
		cur_g = g_cfg.imp_iqgain;
		cur_p = g_cfg.imp_iqphase;
	}
	g_qec_meas = 1;
	g_qsnap_want = 1;
	std::vector<int16_t> snap;
	std::vector<double> acc(QEC_NFFT);
	auto done = [&](int r, const char *w) -> int {
		g_qsnap_want = 0;
		g_qec_meas = 0;
		why = w;
		return r;
	};
	if(from_zero) {
		// the reset is a live knob write: settle the knob-to-monitor round trip before baselining
		std::this_thread::sleep_for(std::chrono::milliseconds(400));
	}
	if(qec_fresh_spectrum(snap, acc, 24)) {
		return done(-1, "monitor snapshots not flowing");
	}
	double tone0 = 0;
	if(g.cw) {
		flip = qec_flip_detect(acc.data(), 0.0, g.fs, 2, 12.0, &tone0);
		if(flip < 0) {
			return done(-1, "tone not measurable over the monitor floor (TX weak/absent on this plan?)");
		}
		qec_resolve_geom(c0, pl, flip, &g);
	} else {
		tone0 = qec_win_db(acc.data(), g.b_tone, g.ref_half);
	}
	int lines[3] = { g.b_tone, g.b_lo, g.b_img };
	double floor_db = qec_floor_db(acc.data(), lines, 3, 2);
	if(floor_db < tone0 - 120.0) {
		// zero-filled accumulations (broken RX stream) read as
		// absurdly deep floors - log10 of empty bins, not physics. No verdict from garbage.
		return done(-1, "monitor spectrum invalid (zero-filled bins - RX stream broken; reload the kernel modules with consumers stopped)");
	}
	double lo0 = qec_win_db(acc.data(), g.b_lo, 2);
	double img0 = qec_win_db(acc.data(), g.b_img, 2);

	auto push_imp = [&]() {
		std::lock_guard<std::mutex> lk(g_mtx);
		g_cfg.imp_dci = cur_dci;
		g_cfg.imp_dcq = cur_dcq;
		g_cfg.imp_iqgain = cur_g;
		g_cfg.imp_iqphase = cur_p;
		g_cfg_ver++;
	};
	int meas_fail = 0;
	auto meas_line = [&](int bin) -> double {
		if(meas_fail) {
			return 0.0;
		}
		// abort cleanly the moment the world changes under the run: session gone, monitor
		// gone, or the user moved the operating point (the loop reassesses and reconverges)
		{
			struct vsg_cfg c;
			{
				std::lock_guard<std::mutex> lk(g_mtx);
				c = g_cfg;
			}
			struct vsg_rate_plan p2;
			resolve_offset_pre(c);
			resolve_plan(c, &p2);
			resolve_offset_post(c, p2);
			if(g_shutdown || !c.tx || !g_running.load() || !g_mon_active.load() || qec_sig(c, p2) != sig) {
				meas_fail = 2;
				return 0.0;
			}
		}
		// the knob-to-monitor round trip is 130-280 ms live (host ring -> VSPA -> analog
		// -> monitor accumulation, ring-position jitter; measured 2026-07-22). Settle past
		// the worst case first or every measurement reads the PREVIOUS knob value.
		std::this_thread::sleep_for(std::chrono::milliseconds(400));
		if(qec_fresh_spectrum(snap, acc, 8)) {
			meas_fail = 1;
			return 0.0;
		}
		return qec_win_db(acc.data(), bin, 2);
	};

	// LO leg: DC pre-bias in DAC counts. Skip only when it already sits at the floor —
	// nulling noise is fiction.
	int lo_skip = !g.lo_ok || (lo0 < floor_db + 6.0);
	if(!lo_skip) {
		struct qec_axis axdc[2] = {
			{ (double)cur_dci, 200.0, 8.0, -4000.0, 4000.0 },
			{ (double)cur_dcq, 200.0, 8.0, -4000.0, 4000.0 },
		};
		double ddc[2] = { from_zero ? 800.0 : 250.0, from_zero ? 800.0 : 250.0 };
		qec_null2d([&]() { return meas_line(g.b_lo); },
			[&](int a, double v) {
				if(a == 0) {
					cur_dci = (int)lrint(v);
				} else {
					cur_dcq = (int)lrint(v);
				}
				push_imp();
			}, axdc, ddc, 2);
	}

	// image leg: cw only (needs the discrete image line), and only when it clears the floor
	int img_skip = !g.img_ok || (img0 < floor_db + 6.0);
	if(!img_skip && !meas_fail) {
		struct qec_axis aximg[2] = {
			{ cur_g, 0.15, 0.01, -3.0, 3.0 },
			{ cur_p, 0.4, 0.03, -6.0, 6.0 },
		};
		double dimg[2] = { from_zero ? 0.5 : 0.2, from_zero ? 1.2 : 0.5 };
		qec_null2d([&]() { return meas_line(g.b_img); },
			[&](int a, double v) {
				if(a == 0) {
					cur_g = v;
				} else {
					cur_p = v;
				}
				push_imp();
			}, aximg, dimg, 2);
	}
	// same settle before the verdict read: the last setv is still in flight
	std::this_thread::sleep_for(std::chrono::milliseconds(400));
	if(meas_fail || qec_fresh_spectrum(snap, acc, 24)) {
		// never leave the emission at a probe excursion: an aborted run restores the trims
		// it started from (a from-zero abort restores the pre-reset ones)
		cur_dci = orig_dci;
		cur_dcq = orig_dcq;
		cur_g = orig_g;
		cur_p = orig_p;
		push_imp();
		return done(-1, meas_fail == 2 ? "operating point moved mid-run" : "monitor snapshots stopped mid-run");
	}
	double tone1 = qec_win_db(acc.data(), g.b_tone, g.ref_half);
	double lo1 = qec_win_db(acc.data(), g.b_lo, 2);
	double img1 = qec_win_db(acc.data(), g.b_img, 2);

	// persist through the normal config door (validation + autosave + cfg_ver)
	char kb[4][32];
	snprintf(kb[0], sizeof(kb[0]), "%d", cur_dci);
	snprintf(kb[1], sizeof(kb[1]), "%d", cur_dcq);
	snprintf(kb[2], sizeof(kb[2]), "%.2f", cur_g);
	snprintf(kb[3], sizeof(kb[3]), "%.2f", cur_p);
	apply_set({ { "imp_dci", kb[0] }, { "imp_dcq", kb[1] }, { "imp_iqgain", kb[2] }, { "imp_iqphase", kb[3] } });
	{
		std::lock_guard<std::mutex> lk(g_qec_mtx);
		g_qec.tone_db = tone1;
		g_qec.floor_dbc = floor_db - tone1;
		g_qec.lo_before = lo0 - tone0;
		g_qec.lo_after = lo1 - tone1;
		g_qec.img_before = img0 - tone0;
		g_qec.img_after = img1 - tone1;
		g_qec.lo_now = lo1 - tone1;
		g_qec.img_now = img1 - tone1;
		g_qec.lo_skipped = lo_skip;
		g_qec.img_skipped = img_skip;
		g_qec.flip = flip == 1 ? 1 : 0;
		g_qec.dci = cur_dci;
		g_qec.dcq = cur_dcq;
		g_qec.iqgain = cur_g;
		g_qec.iqphase = cur_p;
		g_qec.runs++;
		g_qec.at = time(nullptr);
		g_qec.track_at = g_qec.at;
	}
	fprintf(stderr, "vsgd: qec converge%s: LO %.1f -> %.1f dBc%s, image %.1f -> %.1f dBc%s (floor %.1f dBc, dc %d/%d, iq %.2f dB/%.2f deg)\n",
			from_zero ? " (from zero)" : " (refine)", lo0 - tone0, lo1 - tone1, lo_skip ? " [skipped]" : "",
			img0 - tone0, img1 - tone1, img_skip ? " [skipped]" : "", floor_db - tone1, cur_dci, cur_dcq, cur_g, cur_p);
	return done(0, "");
}

// cheap drift check: one spectrum, read the lines, move nothing. Returns 1 = re-null
// warranted, 0 = healthy, -1 = no measurement (transient; eligibility gating handles worse).
static int qec_track(const struct vsg_cfg &c, const struct vsg_rate_plan &pl) {
	struct qec_geom g;
	int flip;
	double lo_conv, img_conv, floor_dbc;
	int lo_skip, img_skip;
	{
		std::lock_guard<std::mutex> lk(g_qec_mtx);
		flip = g_qec.flip;
		lo_conv = g_qec.lo_after;
		img_conv = g_qec.img_after;
		floor_dbc = g_qec.floor_dbc;
		lo_skip = g_qec.lo_skipped;
		img_skip = g_qec.img_skipped;
	}
	if(qec_resolve_geom(c, pl, flip, &g)) {
		return -1;
	}
	g_qec_meas = 1;
	g_qsnap_want = 1;
	std::vector<int16_t> snap;
	std::vector<double> acc(QEC_NFFT);
	int r = qec_fresh_spectrum(snap, acc, 12);
	g_qsnap_want = 0;
	g_qec_meas = 0;
	if(r) {
		return -1;
	}
	double ref = qec_win_db(acc.data(), g.b_tone, g.ref_half);
	double lo = qec_win_db(acc.data(), g.b_lo, 2) - ref;
	double img = qec_win_db(acc.data(), g.b_img, 2) - ref;
	if(lo < -120.0 || img < -120.0) {
		return -1;	// zero-filled spectrum (broken RX stream) - never publish a garbage readout
	}
	{
		std::lock_guard<std::mutex> lk(g_qec_mtx);
		g_qec.lo_now = lo;
		g_qec.img_now = img;
		g_qec.track_at = time(nullptr);
	}
	// re-null when a leg has genuinely drifted: clearly above where the last converge left
	// it AND above an absolute don't-care line AND above what the floor can even show
	if(!lo_skip && lo > lo_conv + 8.0 && lo > -28.0 && lo > floor_dbc + 8.0) {
		return 1;
	}
	if(!img_skip && img > img_conv + 8.0 && img > -25.0 && img > floor_dbc + 8.0) {
		return 1;
	}
	return 0;
}

static void qec_loop_body(void) {
	{
		cpu_set_t set;
		CPU_ZERO(&set);
		CPU_SET(1, &set);	// render core: near-idle while a session runs
		sched_setaffinity(0, sizeof(set), &set);
	}
	std::string held_sig;	// operating point the standing trims were converged FOR
	std::string last_sig;
	int sig_stable = 0;
	int fails = 0;
	int drift_hits = 0;
	time_t next_try = 0;
	while(!g_shutdown) {
		std::this_thread::sleep_for(std::chrono::seconds(1));
		if(g_shutdown) {
			break;
		}
		struct vsg_cfg c;
		{
			std::lock_guard<std::mutex> lk(g_mtx);
			c = g_cfg;
		}
		if(!c.tx || !g_running.load() || !g_mon_active.load()) {
			// trims + held_sig survive a TX stop: the same operating point resumes tracking
			qec_set_state(0, !c.tx ? "waiting for TX" : (c.monitor ? "waiting for the monitor" : "monitor off"));
			last_sig.clear();
			sig_stable = 0;
			drift_hits = 0;
			continue;
		}
		struct vsg_rate_plan pl;
		resolve_offset_pre(c);
		resolve_plan(c, &pl);
		resolve_offset_post(c, pl);
		std::string sig = qec_sig(c, pl);
		if(sig != last_sig) {
			last_sig = sig;
			sig_stable = 0;
			continue;
		}
		// debounce: a user mid-edit must not trigger a converge per keystroke
		if(++sig_stable < 2 && sig != held_sig) {
			continue;
		}
		int force = g_qec_force.exchange(0);
		time_t now = time(nullptr);
		std::string why;
		if(force || sig != held_sig) {
			if(!force && now < next_try) {
				continue;
			}
			qec_set_state(1, "");
			int r = qec_converge(c, pl, sig, 1, why);
			if(r == 0) {
				held_sig = sig;
				fails = 0;
				drift_hits = 0;
				qec_set_state(2, "");
			} else if(r == -2) {
				held_sig.clear();
				qec_set_state(3, why.c_str());
				next_try = now + 15;	// geometry-blocked: cheap recheck, state updates on change
			} else {
				fails = fails < 4 ? fails + 1 : 4;
				qec_set_state(3, why.c_str());
				next_try = now + (5 << fails);	// 10..80 s backoff
				if(force) {
					// a user-forced re-null survives transient failures (e.g. racing the
					// monitor bring-up right after an arm) and retries after the backoff
					g_qec_force = 1;
				}
			}
			continue;
		}
		// tracking: cheap drift check every 10 s; two consecutive hits before a re-null
		// (transient immunity), refine from the standing trims first, escalate from zero
		// only if the refine still can't reach depth
		{
			time_t ta;
			{
				std::lock_guard<std::mutex> lk(g_qec_mtx);
				ta = g_qec.track_at;
			}
			if(now - ta < 10) {
				continue;
			}
		}
		int drift = qec_track(c, pl);
		if(drift <= 0) {
			if(drift == 0) {
				drift_hits = 0;
				// a healthy track heals a stale blocked label (e.g. an aborted converge for
				// an operating point the user immediately left again: the standing trims
				// are the held sig's and they just measured fine)
				qec_set_state(2, "");
			}
			continue;
		}
		if(++drift_hits < 2) {
			continue;
		}
		drift_hits = 0;
		qec_set_state(1, "drift re-null");
		int r = qec_converge(c, pl, sig, 0, why);
		if(r == 0) {
			int poor;
			{
				std::lock_guard<std::mutex> lk(g_qec_mtx);
				poor = !g_qec.lo_skipped && g_qec.lo_after > -28.0 && g_qec.lo_after > g_qec.floor_dbc + 8.0;
			}
			if(poor) {
				r = qec_converge(c, pl, sig, 1, why);
			}
		}
		if(r == 0) {
			held_sig = sig;
			qec_set_state(2, "");
		} else {
			qec_set_state(3, why.c_str());
			next_try = now + 10;
		}
	}
}

// ------------------------------------------------------------------ TX engine

// waveform signature: fields whose change requires a re-render. The RESOLVED plan is part of
// the sig (not just the raw knobs) so any auto-rate outcome change re-renders — the pump only
// adopts bundles whose rate matches the current plan, so a stale sig would starve it.
static std::string wave_sig(const struct vsg_cfg &c, const struct vsg_rate_plan &pl) {
	char b[640];
	snprintf(b, sizeof(b), "%s|%llu|%.1f|%u|%u|%u|%s|%.3f|%.3f|%s|%.3f|%.3f|%.3f|%.3f|%d|%.1f|%.1f|%.2f|%.1f|%.3f|%s|%.4f|%d|%d|%d|%d|%d|%.4f|%.3f|%d|%.1f|%.1f|%d|%d|%d|%d|%d|%d|%.1f|%.1f|%u|%u|%d|%d|%s|%d",
		c.mode.c_str(), (unsigned long long)pl.fs, pl.fs_int, pl.sps, pl.m1, pl.m2, c.am_shape.c_str(), c.am_rate_hz, c.am_depth,
		c.am_shape.c_str(), c.fm_rate_hz, c.fm_dev_hz, c.pulse_w_us, c.pulse_p_us, c.mt_tones, c.mt_space_hz,
		c.sweep_span_hz, c.sweep_time_ms, c.awgn_bw_hz, c.alpha, c.constname.c_str(), c.alpha, c.span, c.sps,
		c.diffenc, c.oqpsk, c.fsk_bps, c.fsk_h, c.fsk_bt, c.fsk_sps, c.symrate, c.fsk_symrate, c.ofdm_nfft, c.ofdm_cp, c.ofdm_win,
		c.ofdm_nsc, c.ofdm_bps, c.ofdm_pilot, c.ofdm_bw_hz, c.arb_rate, c.seed, g_arb_ver, c.cn_on,
		c.ble_ch, c.ble_name.c_str(), c.ble_interval_ms);
	return b;
}

static void tx_thread(void) {
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(2, &set);
	sched_setaffinity(0, sizeof(set), &set);

	rfnm::device *dev = nullptr;
	int dev_mon = 0;		// session built with the monitor RX lane declared (composition)
	std::shared_ptr<ring_bundle> live;	// bundle currently playing
	struct vsg_txpb pb;
	memset(&pb, 0, sizeof(pb));
	struct vsg_noise nz;			// live-noise state (AWGN mode)
	struct vsg_noise cn;			// C/N impairment state
	int cn_ready = 0;
	struct vsg_pnoise pnz;			// K-C8 phase-noise impairment state (live param)
	memset(&pnz, 0, sizeof(pnz));
	int pn_ready = 0;
	double pn_dbc_cur = 0.0;
	double pn_bw_cur = 0.0;
	uint64_t pn_rate_cur = 0;
	auto mon_last_try = std::chrono::steady_clock::now() - std::chrono::seconds(10);
	auto wd_grace_until = std::chrono::steady_clock::now();	// arm grace: no freeze verdict mid-arm
	std::vector<int16_t> stage;		// live-noise staging buffer
	std::thread mon;

	struct rfnm::tx_buf txbuf[NBUF] = {};	// zero elem_cnt: tx_qbuf validates it
	std::queue<struct rfnm::tx_buf *> freeq;
	size_t bufsize = 0;
	uint32_t elems = 0;
	// Feed pacing: positional TX has NO kernel backpressure - every packet
	// is copied into the free-running DAC ring immediately (place or drop) and the buffer
	// returns, so an unpaced pump free-runs (msps read 2x the rate), feed_pos races past the
	// ~5 ms ahead-window (rfnm_tx_max_latency_slots) and every packet beyond it is tossed:
	// the 31-52% placed / late split. Feed lead is the CLIENT's contract - pace the feed
	// against the device phytimer (61.44 MHz, same crystal as the ring: drift-free) holding
	// lead ~2.5 ms, mid-window between min_margin (1 ms) and max latency (5 ms).
	int in_flight = 0;
	uint32_t k_inflight = 0;
	uint64_t sent = 0;
	double pace_lead_ticks = 153600.0;	// 2.5 ms at 61.44M
	uint32_t pace_stamp32 = 0;		// phytimer stamp of the last queued POS packet
	int pace_stamp_valid = 0;
	auto pace_stat_last = std::chrono::steady_clock::now();
	// D5 one-clock: device "now" = one clock_now per 1 s refresh + host-monotonic
	// extrapolation between refreshes (the spectrumd host-tick-map pattern; drift
	// over 1 s is far under the 2.5 ms pace window)
	int pace_clk_valid = 0;
	uint64_t pace_clk_tick = 0;
	auto pace_clk_host = std::chrono::steady_clock::now();
	auto dev_now32 = [&](uint32_t *dn) -> int {
		if(!pace_clk_valid) {
			return 0;
		}
		double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - pace_clk_host).count();
		*dn = (uint32_t)(pace_clk_tick + (uint64_t)(el * 61440000.0));
		return 1;
	};
	uint64_t dev_rate = 0;
	int64_t dev_freq = 0;
	int dev_power = -1000;
	int dev_mon_gain = -1000;
	double dev_off = -1e18;		// resolved offset applied to the LO (fc semantics)
	std::string dev_txpath;
	std::string applied_sig;
	uint32_t applied_ver = 0;
	uint32_t preview_idle_ver = 0;
	auto tlast = std::chrono::steady_clock::now();

	auto stop_monitor = [&]() {
		if(mon.joinable()) {
			g_mon_stop = 1;
			mon.join();
			g_mon_stop = 0;
		}
	};

	// mute = intentional TX-off (or shutdown): RF_OFF the channel before detaching — the
	// kernel's DAC ring free-runs and REPLAYS the last content after the client leaves, so
	// without it the tone keeps radiating at full level (observed: tx=0 left the
	// +43 dB tone on air through all three toggle cycles). Rebuild teardowns skip the mute:
	// the next arm re-applies RF_ON within ~2 s and the extra RF churn costs FE settles.
	auto teardown = [&](int mute) {
		stop_monitor();
		if(dev) {
			if(mute) {
				try {
					rfnm::ch_helper ch = dev->tx_ch_helper(0);
					dev->set_tx_channel_status(ch.id, RFNM_CH_RF_OFF, RFNM_CH_STREAM_OFF);
					dev->apply(ch.apply);
				} catch(const std::exception &e) {
					fprintf(stderr, "vsgd: teardown RF_OFF apply failed (%s) - carrier may persist\n", e.what());
				}
			}
			dev->tx_work_stop();
			delete dev;
			dev = nullptr;
		}
		if(pn_ready) {
			vsg_pnoise_free(&pnz);
			pn_ready = 0;
		}
		while(!freeq.empty()) {
			freeq.pop();
		}
		for(int i = 0; i < NBUF; i++) {
			free(txbuf[i].buf);
			txbuf[i].buf = nullptr;
		}
		live.reset();
		bufsize = 0;
		elems = 0;
		applied_ver = 0;
		applied_sig.clear();
		g_running = 0;
		g_applied_ver = 0;
		g_msps = 0.0;
		g_looped = 0;
		g_ring_rms = 0;
		g_ring_peak = 0;
	};

	struct vsg_rate_plan pl;
	uint32_t plan_ver = 0;
	uint32_t wd_placed_last = 0;
	int wd_dead_s = 0;

	while(!g_shutdown) {
		struct vsg_cfg c;
		{
			std::lock_guard<std::mutex> lk(g_mtx);
			c = g_cfg;
		}
		uint32_t ver = g_cfg_ver.load();
		if(ver != plan_ver) {
			resolve_plan(c, &pl);
			plan_ver = ver;
		}
		resolve_offset_pre(c);
		resolve_offset_post(c, pl);
		if(c.offset_auto && c.offset_hz != g_cfg.offset_hz) {
			std::lock_guard<std::mutex> lk(g_mtx);
			g_cfg.offset_hz = c.offset_hz;	// derived state for status/qec - no ver churn
		}
		g_beat_bins = (int)lround((c.offset_hz - (double)pl.fs / 32.0) / (double)pl.fs * 4096.0);

		if(!c.tx) {
			if(dev) {
				teardown(1);
			}
			if(ver != preview_idle_ver) {
				// config changed while idle: render a preview (and keep the bundle warm so
				// the next TX enable starts instantly if the config didn't change again)
				preview_idle_ver = ver;
				request_render(ver, 0);
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			continue;
		}

		// -------- TX requested --------
		if(!dev) {
			try {
				dev = new rfnm::device(rfnm::TRANSPORT_LOCAL);
			} catch(const std::exception &e) {
				set_err(std::string("device open failed: ") + e.what());
				std::lock_guard<std::mutex> lk(g_mtx);
				g_cfg.tx = 0;
				continue;
			}
			dev_rate = 0;
			dev_freq = 0;
			dev_power = -1000;
			dev_mon_gain = -1000;
			dev_off = -1e18;
			dev_txpath.clear();
			if(const struct rfnm_api_tx_ch *tc = dev->get_tx_channel(0)) {
				g_pwr_min = tc->power_range.min;
				g_pwr_max = (int)tc->power_range.max;
			}
		}

		// rate change (or first start) restarts the stream completely
		if(bufsize && pl.fs != dev_rate) {
			teardown(0);
			continue;
		}

		// waveform delta -> background render (pump keeps playing the old ring meanwhile)
		std::string sig = wave_sig(c, pl);
		if(sig != applied_sig) {
			applied_sig = sig;
			request_render(ver, 0);
		}

		// pick up a freshly rendered bundle (initial or swap)
		std::shared_ptr<ring_bundle> next;
		{
			std::lock_guard<std::mutex> lk(g_ring_mtx);
			if(g_ring_next && g_ring_next->rate == pl.fs) {
				next = g_ring_next;
				g_ring_next.reset();
			}
		}
		if(next) {
			live = next;
			pb.ring = live->ring;
			pb.ring_len = live->live_noise ? 0 : live->ring_len;
			// K-R9 period pad: BLE plays its advertising gap as zeros beyond the burst ring
			pb.period = (!live->live_noise && live->period > pb.ring_len) ? live->period : pb.ring_len;
			pb.pos = 0;
			if(live->live_noise) {
				vsg_noise_init(&nz, live->ring, live->ring_len, live->noise_seed);
			}
			cn_ready = 0;
			g_looped = !live->live_noise;
			g_ring_rms = live->rms_ddb;
			g_ring_peak = live->peak;
			g_ring_exact = live->exact;
			g_applied_ver = live->cfg_ver;
		}

		if(!live) {
			// first bundle still rendering
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			continue;
		}

		// channel-level deltas RESTART the stream. They used to apply live, but any apply on
		// a running TX session re-mints the kernel's positional anchor (epoch bump) and the
		// feed session's stamps then land outside the absolute window — mass late/wild drops,
		// pacer free-run, "the tone died when I retuned". A clean rebuild re-arms in ~2 s
		// and the pacer starts exact. An in-place epoch-wait + feed-re-seek dance is the
		// future optimization.
		if(bufsize && (c.freq != dev_freq || c.power != dev_power || c.txpath != dev_txpath ||
				c.offset_hz != dev_off || (dev_mon && c.mon_gain != dev_mon_gain))) {
			fprintf(stderr, "vsgd: channel delta (freq/power/path/offset/mon_gain) on a live positional stream - rebuilding\n");
			teardown(0);
			continue;
		}
		if(!bufsize || pl.fs != dev_rate) {
			rfnm_api_failcode err;
			if(pl.fs != dev_rate) {
				if((err = dev->set_samp_rate(pl.fs))) {
					set_err(std::string("set_samp_rate: ") + rfnm::device::failcode_to_string(err));
					std::lock_guard<std::mutex> lk(g_mtx);
					g_cfg.rate = dev_rate ? dev_rate : 61440000;
					g_cfg.rate_auto = 0;	// resolver output was refused: pin the last-good manual rate
					g_cfg_ver++;		// plan cache keys on the version
					continue;
				}
				dev_rate = pl.fs;
			}
			rfnm::ch_helper ch = dev->tx_ch_helper(0);
			dev->set_tx_channel_status(ch.id, RFNM_CH_RF_ON, RFNM_CH_STREAM_ON);
			dev->set_tx_channel_freq(ch.id, c.freq - (int64_t)llround(c.offset_hz));	// LO parks below fc
			dev->set_tx_channel_power(ch.id, (int8_t)c.power);
			dev->set_tx_channel_path(ch.id, rfnm::device::string_to_rf_path(c.txpath));
			// TX RFIC LPF tracks the sample rate; IQ-verified (0.6 dB in-band ripple at 61)
			dev->set_tx_channel_rfic_lpf_bw(ch.id, (int16_t)std::max<int64_t>(5, (int64_t)(pl.fs / 1000000)));
			// single-client composition: a session that will
			// monitor DECLARES the RX lane here, in the same apply as the TX channel -
			// one stream word, one arm. The monitor thread never applies. RX LO follows
			// the TX freq through this same block on retunes (freq applies don't touch
			// the stream word). Toggling c.monitor mid-session = a composition change
			// = session rebuild (handled below). NO rate table here: the driver's
			// planner owns duplex validity - a refused duplex bring-up falls back to
			// TX-only below and records the denial for /status + the lifecycle.
			dev_mon = (c.monitor && !mon_denied(pl.fs));
			uint16_t amask = ch.apply;
			if(dev_mon) {
				rfnm::ch_helper rch = dev->rx_ch_helper(0);
				dev->set_rx_channel_status(rch.id, RFNM_CH_RF_ON, RFNM_CH_STREAM_ON);
				// monitor RX LO sits fs/MON_LO_DIV BELOW fc (= exactly QEC_SHIFT_BINS
				// fine bins at any rate): keeps the tone off the receiver's DC bin while
				// the capture stays centered on the emitted waveform. The PSD fold and
				// the QEC windows compensate (qecmath.h; geometry note at the QEC run).
				// RX LO = fc - fs/32 (design rule: in-monitor TX QEC is mandatory,
				// so the LOs MUST be separated - the leak must land off the DC bin; and the
				// pane must stay essentially whole - the unsampled sliver is only fs/32).
				// Geometry: tone +shift, TX LO leak at shift-offset (measurable), image at
				// shift-2*offset. The SXT<->SXR beat family that separation costs sits at
				// k*(offset-shift) products - the ALWAYS-ON display mask tracks and hides
				// them (k>=2; the k=1 line IS the real leak and stays visible).
				dev->set_rx_channel_freq(rch.id, c.freq - (int64_t)(pl.fs / MON_LO_DIV));
				dev->set_rx_channel_gain(rch.id, (int8_t)c.mon_gain);
				dev->set_rx_channel_rfic_lpf_bw(rch.id, (int16_t)std::max<int64_t>(5, (int64_t)(pl.fs / 1000000)));
				dev->set_rx_channel_path(rch.id, rfnm::device::string_to_rf_path(c.mon_path));
				dev->set_rx_channel_fm_notch(rch.id, RFNM_FM_NOTCH_OFF);
				amask |= rch.apply;
			}
			rfnm_api_failcode aerr;
			// the combined duplex bring-up apply does two channels' work (TX chain +
			// RX SX tune + LB path) - the default apply timeout is too tight for it
			if((aerr = dev->apply(amask, true, 2000000)) && dev_mon) {
				// the driver refused the duplex word at this rate (planner/registry
				// truth) - fall back to TX-only, remember the denial, monitor off.
				fprintf(stderr, "vsgd: duplex bring-up refused at %llu (%s) - TX-only fallback, monitor unavailable at this rate\n",
					(unsigned long long)pl.fs, rfnm::device::failcode_to_string(aerr));
				g_mon_denied_fs = pl.fs;
				g_mon_denied_ver = g_cfg_ver.load();
				dev_mon = 0;
				rfnm::ch_helper rch = dev->rx_ch_helper(0);
				dev->set_rx_channel_status(rch.id, RFNM_CH_RF_OFF, RFNM_CH_STREAM_OFF);
				aerr = dev->apply(ch.apply, true, 2000000);
			}
			if(aerr) {
				// a refused bring-up apply is deterministic (device-side validation /
				// no DCS plan) — retrying loops and "fixing" the config lies. TX off,
				// config KEPT, reason surfaced. (The old path reset freq toward 2450
				// and retried forever: an hour of dark-air confusion on 2026-07-22.)
				set_err(std::string("apply refused: ") + rfnm::device::failcode_to_string(aerr) + " - tx off, config kept");
				std::lock_guard<std::mutex> lk(g_mtx);
				g_cfg.tx = 0;
				continue;
			}
			dev_freq = c.freq;
			dev_power = c.power;
			dev_mon_gain = c.mon_gain;
			dev_off = c.offset_hz;
			dev_txpath = c.txpath;
		}

		// stream start (bundle exists, channel configured)
		if(!bufsize) {
			uint8_t bpe;
			dev->set_stream_format(rfnm::STREAM_FORMAT_CS16, &bufsize, &bpe);
			elems = (uint32_t)(bufsize / bpe);
			for(int i = 0; i < NBUF; i++) {
				txbuf[i].buf = (uint8_t *)malloc(bufsize);
				freeq.push(&txbuf[i]);
			}
			stage.resize((size_t)elems * 2);
			// 240000 samples ~= 937 of the kernel's 1200-slot window (256 samples/slot),
			// headroom for the arm anchor + jitter; >= 2 bufs so the pump can ping-pong
			int64_t win = 240000;
			if(const char *e = getenv("RFNM_VSG_INFLIGHT_SAMPLES")) {
				int64_t v = atoll(e);
				if(v > 0) {
					win = v;
				}
			}
			k_inflight = (uint32_t)std::min<int64_t>(NBUF, std::max<int64_t>(2, elems ? win / elems : 2));
			in_flight = 0;
			pace_stamp_valid = 0;
			fprintf(stderr, "vsgd: tx stream: %u elems/buf, in-flight cap %u bufs (%.1f ms at %.2f MS/s)\n",
					elems, k_inflight, 1000.0 * k_inflight * elems / (double)pl.fs, pl.fs / 1e6);
			// one buffer must START inside the kernel's ~5 ms ahead-window; a buffer LONGER
			// than the window makes back-to-back stamps unplaceable at any pacing;
			// auto-rate plans never land here (12.5 MS/s ladder floor) — manual rates can
			if(1000.0 * elems / (double)pl.fs > 4.0) {
				fprintf(stderr, "vsgd: WARNING: %.1f ms buffers exceed the ~5 ms positional window at %.2f MS/s - TX will drop; use a higher rate until the kernel window scales\n",
						1000.0 * elems / (double)pl.fs, pl.fs / 1e6);
			}
			dev->tx_work_start(rfnm::TX_LATENCY_POLICY_RELAXED);
			set_err("");
			wd_grace_until = std::chrono::steady_clock::now() + std::chrono::seconds(8);
			g_running = 1;
			applied_ver = ver;
			sent = 0;
			tlast = std::chrono::steady_clock::now();
		}

		// RX monitor lifecycle: runs ONLY when the session was BUILT with the RX lane
		// declared (dev_mon). A monitor toggle mid-session is a composition change:
		// rebuild the session (priced like any other session event - by design).
		int mon_ok = !mon_denied(pl.fs);	// learned from the driver: duplex refused at this rate for this config
		if((c.monitor && mon_ok) != dev_mon && g_running.load()) {
			fprintf(stderr, "vsgd: monitor composition change (%d -> %d) - rebuilding the session\n", dev_mon, c.monitor && mon_ok);
			teardown(0);
			continue;
		}
		if(c.monitor && mon_ok && dev_mon && !g_mon_active.load() && g_running.load() &&
				std::chrono::steady_clock::now() - mon_last_try > std::chrono::seconds(5)) {	// cooldown: a failing monitor must not spam applies
			mon_last_try = std::chrono::steady_clock::now();
			g_mon_active = 1;
			stop_monitor();	// join any finished thread object
			mon = std::thread(monitor_body, dev, pl.fs, c.freq, c.mon_gain, c.mon_path);
		} else if((!c.monitor || !mon_ok) && g_mon_active.load()) {
			stop_monitor();
		}

		// -------- pump --------
		struct pb_params pp;
		pb_derive(c, pl.fs, live.get(), &pp);
		pb.gain_q15 = pp.gain_q15;
		pb.rot_dphase = pp.rot_dphase;
		pb.conj = pp.conj;
		memcpy(pb.m_q14, pp.m_q14, sizeof(pb.m_q14));
		pb.dc_i = pp.dc_i;
		pb.dc_q = pp.dc_q;
		pb.gate_on = 1;
		if(pp.cn_gain_q15 && live->cn_pool && !cn_ready) {
			vsg_noise_init(&cn, live->cn_pool->data(), CN_POOL_LEN, CN_POOL_SEED + 1);
			cn_ready = 1;
		}

		// K-C8 phase noise: live playback param (no re-render); re-init on any param/rate change
		if(c.pn_dbc != 0.0) {
			if(!pn_ready || c.pn_dbc != pn_dbc_cur || c.pn_bw_hz != pn_bw_cur || pl.fs != pn_rate_cur) {
				if(pn_ready) {
					vsg_pnoise_free(&pnz);
					pn_ready = 0;
				}
				if(vsg_pnoise_init(&pnz, PN_POOL_LEN, (double)pl.fs, c.pn_bw_hz, c.pn_dbc, CN_POOL_SEED + 2) == 0) {
					pn_ready = 1;
					pn_dbc_cur = c.pn_dbc;
					pn_bw_cur = c.pn_bw_hz;
					pn_rate_cur = pl.fs;
				} else {
					set_err("phase-noise init failed");
					std::lock_guard<std::mutex> lk(g_mtx);
					g_cfg.pn_dbc = 0.0;
				}
			}
		} else if(pn_ready) {
			vsg_pnoise_free(&pnz);
			pn_ready = 0;
		}

		// ---- feed pacer: hold the feed lead ~2.5 ms ----
		// The queued packet's own POS stamp (buf->phytimer, minted by tx_qbuf) IS the feed
		// position in phytimer ticks - pace by holding (stamp - device-now) at the target,
		// mid-window between the kernel's min margin (~1 ms) and max latency (~5 ms). No
		// rate mapping, no drift, self-healing across tx_t0 re-mints.
		{
			auto snow = std::chrono::steady_clock::now();
			if(snow - pace_stat_last > std::chrono::seconds(1)) {
				pace_stat_last = snow;
				{
					uint64_t te = 0;
					if(!dev->clock_now(&te)) {
						pace_clk_tick = te;
						pace_clk_host = std::chrono::steady_clock::now();
						pace_clk_valid = 1;
					}
				}
				// refresh the status snapshot the tick extrapolation rides on, and pick up
				// the kernel placement truth (published in /status - the positional drop surface)
				struct rfnm::health hl = {};
				uint32_t pld = 0;
				if(!dev->get_health(&hl)) {
					pld = hl.tx_pos_placed;
					g_pos_placed = pld;
					g_pos_late = hl.tx_pos_late + hl.tx_pos_stale + hl.tx_pos_misaligned;
					// placement watchdog + self-heal: kernel placement frozen with buffers
					// in flight = a green dead TX; a full stream rebuild (close + reopen =
					// new session) revives it. Known causes: the
					// ~1% arm lottery ("pace BAD (0 slots)" session fault) and any
					// stream-state bounce on a live session; the historical
					// first-session pause is the same surface. The message asserts NO
					// cause — the old "fw heartbeat" text mis-attributed for 9 days
					// (that fw path fired 0 times).
					if(g_running.load() && in_flight > 0 && pld == wd_placed_last &&
							std::chrono::steady_clock::now() > wd_grace_until) {
						if(++wd_dead_s >= 2) {
							g_heals++;
							fprintf(stderr, "vsgd: TX placement frozen %d s - rebuilding the stream (heal #%u)\n",
									wd_dead_s, g_heals.load());
							set_err("TX stalled (kernel placement paused) - auto-recovering");
							teardown(0);
							wd_dead_s = 0;
							std::this_thread::sleep_for(std::chrono::milliseconds(g_heals.load() > 3 ? 5000 : 500));
							continue;
						}
					} else {
						if(wd_dead_s == 0 && pld != wd_placed_last) {
							std::string e = get_err();
							if(e.find("auto-recovering") != std::string::npos) {
								set_err("");	// healed: placement is moving again
							}
						}
						wd_dead_s = 0;
					}
					wd_placed_last = pld;
				}
				if(getenv("RFNM_VSG_PACE_DEBUG")) {
					uint32_t dn = 0;
					int ok = dev_now32(&dn);
					fprintf(stderr, "vsgd: pace dbg: lead=%.2f ms (stamp %u now %u ok %d)\n",
							pace_stamp_valid && ok ? (double)(int32_t)(pace_stamp32 - dn) / 61440.0 : -1.0,
							pace_stamp32, dn, ok);
				}
			}
		}
		int queued = 0;
		double pace_over_us = 0.0;	// >0: pace-limited, sleep this off
		while(!freeq.empty() && in_flight < (int)k_inflight) {
			if(pace_stamp_valid) {
				uint32_t dn;
				if(dev_now32(&dn)) {
					double lead = (double)(int32_t)(pace_stamp32 - dn);
					if(lead > pace_lead_ticks) {
						pace_over_us = (lead - pace_lead_ticks) / 61.44;
						break;
					}
				}
			}
			struct rfnm::tx_buf *b = freeq.front();
			int16_t *out = (int16_t *)b->buf;
			if(live->live_noise) {
				// AWGN: pool through K-R8 into the stage, impairment chain via K-R9 over it
				vsg_noise_add(&nz, NULL, stage.data(), elems, pp.gain_q15);
				struct vsg_txpb tpb = pb;
				tpb.ring = stage.data();
				tpb.ring_len = elems;
				tpb.period = elems;
				tpb.pos = 0;
				tpb.gain_q15 = 32767;	// level already applied by K-R8
				vsg_tx_playback(&tpb, out, elems);
				pb.rot_phase = tpb.rot_phase;	// keep the offset rotator continuous across buffers
			} else {
				vsg_tx_playback(&pb, out, elems);
			}
			if(pn_ready) {
				vsg_pnoise_run(&pnz, out, out, elems);	// multiplicative: on the signal, before additive C/N
			}
			if(pp.cn_gain_q15 && cn_ready) {
				vsg_noise_add(&cn, out, out, elems, pp.cn_gain_q15);
			}
			if(!dev->tx_qbuf(b)) {
				freeq.pop();
				sent++;
				queued++;
				in_flight++;
				if(b->tx_flags & (1u << 2)) {	// RFNM_TX_FLAG_POS_VALID: stamp minted
					pace_stamp32 = b->phytimer;
					pace_stamp_valid = 1;
				}
			} else {
				g_stalls++;
				break;
			}
		}
		struct rfnm::tx_buf *db;
		while(!dev->tx_dqbuf(&db)) {
			freeq.push(db);
			in_flight--;
		}
		if(!queued) {
			// pace-limited: sleep off the excess lead; otherwise (no free buf) short poll
			int64_t us = 200;
			if(pace_over_us > 0.0) {
				us = std::max<int64_t>(200, std::min<int64_t>((int64_t)pace_over_us, 20000));
			}
			std::this_thread::sleep_for(std::chrono::microseconds(us));
		}

		auto tnow = std::chrono::steady_clock::now();
		auto us = std::chrono::duration_cast<std::chrono::microseconds>(tnow - tlast);
		if(us.count() >= 1000000) {
			g_msps = (double)sent * elems / (double)us.count();
			g_bufs += sent;
			sent = 0;
			tlast = tnow;
		}
	}
	teardown(1);
}

// ------------------------------------------------------------------ presets

static std::string sanitize_name(std::string n) {
	std::string out;
	for(char ch : n) {
		if(isalnum((unsigned char)ch) || ch == '_' || ch == '-') {
			out += ch;
		}
	}
	if(out.size() > 32) {
		out.resize(32);
	}
	return out;
}

static std::string g_preset_last;	// under g_mtx

// %XX + '+' decoding for string-valued params (ble_name); numeric params never need it
static std::string url_decode(const std::string &s) {
	std::string out;
	for(size_t i = 0; i < s.size(); i++) {
		if(s[i] == '+') {
			out += ' ';
		} else if(s[i] == '%' && i + 2 < s.size() && isxdigit((unsigned char)s[i + 1]) && isxdigit((unsigned char)s[i + 2])) {
			char h[3] = { s[i + 1], s[i + 2], 0 };
			out += (char)strtol(h, nullptr, 16);
			i += 2;
		} else {
			out += s[i];
		}
	}
	return out;
}

static std::string url_encode(const std::string &s) {
	std::string out;
	char h[8];
	for(char ch : s) {
		if(isalnum((unsigned char)ch) || ch == '-' || ch == '_' || ch == '.') {
			out += ch;
		} else {
			snprintf(h, sizeof(h), "%%%02X", (unsigned char)ch);
			out += h;
		}
	}
	return out;
}

static std::string cfg_to_query(const struct vsg_cfg &c) {
	char b[2000];
	char dbms[16], rates[24];
	if(std::isnan(c.dbm)) {
		snprintf(dbms, sizeof(dbms), "off");
	} else {
		snprintf(dbms, sizeof(dbms), "%.1f", c.dbm);
	}
	if(c.rate_auto) {
		snprintf(rates, sizeof(rates), "auto");
	} else {
		snprintf(rates, sizeof(rates), "%llu", (unsigned long long)c.rate);
	}
	snprintf(b, sizeof(b),
		"mode=%s&rate=%s&freq=%lld&power=%d&txpath=%s&level=%.1f&offset=%.0f&dbm=%s"
		"&am_shape=%s&am_rate=%.1f&am_depth=%.0f&fm_rate=%.1f&fm_dev=%.0f"
		"&pulse_w=%.1f&pulse_p=%.1f&mt_tones=%d&mt_space=%.0f&sweep_span=%.0f&sweep_time=%.2f&awgn_bw_hz=%.0f"
		"&const=%s&alpha=%.2f&span=%d&sps=%d&symrate=%.1f&diff=%d&oqpsk=%d"
		"&fsk_bps=%d&fsk_h=%.3f&fsk_bt=%.2f&fsk_sps=%d&fsk_symrate=%.1f"
		"&ofdm_nfft=%d&ofdm_cp=%d&ofdm_win=%d&ofdm_nsc=%d&ofdm_bps=%d&ofdm_pilot=%d&ofdm_bw_hz=%.0f"
		"&ble_ch=%d&ble_name=%s&ble_interval_ms=%d"
		"&arb_rate=%.0f&seed=%u"
		"&imp_iqgain=%.2f&imp_iqphase=%.2f&imp_dci=%d&imp_dcq=%d&imp_conj=%d&cn_on=%d&cn_db=%.1f&pn_dbc=%.1f&pn_bw_hz=%.0f"
		"&monitor=%d&mon_gain=%d&mon_path=%s",
		c.mode.c_str(), rates, (long long)c.freq, c.power, c.txpath.c_str(), c.level_db, c.offset_hz, dbms,
		c.am_shape.c_str(), c.am_rate_hz, c.am_depth, c.fm_rate_hz, c.fm_dev_hz,
		c.pulse_w_us, c.pulse_p_us, c.mt_tones, c.mt_space_hz, c.sweep_span_hz, c.sweep_time_ms, c.awgn_bw_hz,
		c.constname.c_str(), c.alpha, c.span, c.sps, c.symrate, c.diffenc, c.oqpsk,
		c.fsk_bps, c.fsk_h, c.fsk_bt, c.fsk_sps, c.fsk_symrate,
		c.ofdm_nfft, c.ofdm_cp, c.ofdm_win, c.ofdm_nsc, c.ofdm_bps, c.ofdm_pilot, c.ofdm_bw_hz,
		c.ble_ch, url_encode(c.ble_name).c_str(), c.ble_interval_ms,
		c.arb_rate, c.seed,
		c.imp_iqgain, c.imp_iqphase, c.imp_dci, c.imp_dcq, c.imp_conj, c.cn_on, c.cn_db, c.pn_dbc, c.pn_bw_hz,
		c.monitor, c.mon_gain, c.mon_path.c_str());
	return b;
}

// THE config document (webgui/API.md 4.3): flat keys = the /set vocabulary exactly (what
// cfg_to_query persists and apply_set consumes - one vocabulary, three views), plus tx (never
// persisted - boards wake TX-off) and the read-only meta tail. Numbers use cfg_to_query's
// formats so a GET->PUT round-trip is value-stable; flag keys are 0/1 ints (apply_set atoi's).
static std::string cfg_json(void) {
	std::lock_guard<std::mutex> lk(g_mtx);
	const struct vsg_cfg &c = g_cfg;
	char b[3000];
	char dbms[16], rates[24];
	if(std::isnan(c.dbm)) {
		snprintf(dbms, sizeof(dbms), "null");
	} else {
		snprintf(dbms, sizeof(dbms), "%.1f", c.dbm);
	}
	if(c.rate_auto) {
		snprintf(rates, sizeof(rates), "0");
	} else {
		snprintf(rates, sizeof(rates), "%llu", (unsigned long long)c.rate);
	}
	snprintf(b, sizeof(b),
		"{\"tx\":%d,\"mode\":\"%s\",\"rate\":%s,\"freq\":%lld,\"power\":%d,\"txpath\":\"%s\",\"level\":%.1f,\"offset\":%.0f,\"dbm\":%s,"
		"\"am_shape\":\"%s\",\"am_rate\":%.1f,\"am_depth\":%.0f,\"fm_rate\":%.1f,\"fm_dev\":%.0f,"
		"\"pulse_w\":%.1f,\"pulse_p\":%.1f,\"mt_tones\":%d,\"mt_space\":%.0f,\"sweep_span\":%.0f,\"sweep_time\":%.2f,\"awgn_bw_hz\":%.0f,"
		"\"const\":\"%s\",\"alpha\":%.2f,\"span\":%d,\"sps\":%d,\"symrate\":%.1f,\"diff\":%d,\"oqpsk\":%d,"
		"\"fsk_bps\":%d,\"fsk_h\":%.3f,\"fsk_bt\":%.2f,\"fsk_sps\":%d,\"fsk_symrate\":%.1f,"
		"\"ofdm_nfft\":%d,\"ofdm_cp\":%d,\"ofdm_win\":%d,\"ofdm_nsc\":%d,\"ofdm_bps\":%d,\"ofdm_pilot\":%d,\"ofdm_bw_hz\":%.0f,"
		"\"ble_ch\":%d,\"ble_interval_ms\":%d,\"arb_rate\":%.0f,\"seed\":%u,"
		"\"imp_iqgain\":%.2f,\"imp_iqphase\":%.2f,\"imp_dci\":%d,\"imp_dcq\":%d,\"imp_conj\":%d,\"cn_on\":%d,\"cn_db\":%.1f,\"pn_dbc\":%.1f,\"pn_bw_hz\":%.0f,"
		"\"monitor\":%d,\"mon_gain\":%d,\"mon_path\":\"%s\","
		"\"cfg_ver\":%u,\"applied_ver\":%u,\"board\":\"%s\",\"tx_policy\":\"%s\",\"txpath_locked\":%s",
		c.tx, c.mode.c_str(), rates, (long long)c.freq, c.power, c.txpath.c_str(), c.level_db, c.offset_hz, dbms,
		c.am_shape.c_str(), c.am_rate_hz, c.am_depth, c.fm_rate_hz, c.fm_dev_hz,
		c.pulse_w_us, c.pulse_p_us, c.mt_tones, c.mt_space_hz, c.sweep_span_hz, c.sweep_time_ms, c.awgn_bw_hz,
		c.constname.c_str(), c.alpha, c.span, c.sps, c.symrate, c.diffenc, c.oqpsk,
		c.fsk_bps, c.fsk_h, c.fsk_bt, c.fsk_sps, c.fsk_symrate,
		c.ofdm_nfft, c.ofdm_cp, c.ofdm_win, c.ofdm_nsc, c.ofdm_bps, c.ofdm_pilot, c.ofdm_bw_hz,
		c.ble_ch, c.ble_interval_ms, c.arb_rate, c.seed,
		c.imp_iqgain, c.imp_iqphase, c.imp_dci, c.imp_dcq, c.imp_conj, c.cn_on, c.cn_db, c.pn_dbc, c.pn_bw_hz,
		c.monitor, c.mon_gain, c.mon_path.c_str(),
		g_cfg_ver.load(), g_applied_ver.load(), g_board_name, vsg_tx_policy_str(g_tx_policy),
		g_tx_policy == VSG_TXPOL_EMBED ? "true" : "false");
	std::string j = b;
	j += ",\"ble_name\":\"" + rfnm::jesc(c.ble_name) + "\"";
	j += ",\"last_error\":\"" + rfnm::jesc(g_policy_err) + "\"}";
	return j;
}

// PUT /config body -> the apply_set kv map (ONE apply path: JSON and the historical query
// format funnel into the same validator). Numbers -> %.17g strings (atoi/atof round-trip),
// bools -> 1/0, null -> skipped except dbm (null = off), ble_name url-encoded on the way in
// because apply_set url_decodes it (presets store it encoded - byte-identical both routes).
static bool config_from_json(const std::string &body, std::map<std::string, std::string> &kv, std::string &perr) {
	rfnm::jv doc;
	if(!rfnm::jparse(body, doc) || doc.t != rfnm::jv::OBJ) {
		perr = "bad JSON (object of flat keys expected)";
		return false;
	}
	for(const auto &e : doc.o) {
		const rfnm::jv &v = e.second;
		if(v.t == rfnm::jv::STR) {
			kv[e.first] = e.first == "ble_name" ? url_encode(v.s) : v.s;
		} else if(v.t == rfnm::jv::NUM) {
			char nb[32];
			snprintf(nb, sizeof(nb), "%.17g", v.n);
			kv[e.first] = nb;
		} else if(v.t == rfnm::jv::BOO) {
			kv[e.first] = v.b ? "1" : "0";
		} else if(v.t == rfnm::jv::NUL) {
			if(e.first == "dbm") {
				kv[e.first] = "off";
			}
		} else {
			perr = "key '" + e.first + "' must be a scalar";
			return false;
		}
	}
	return true;
}

// ------------------------------------------------------------------ HTTP

// case-insensitive Content-Length extraction (headers are case-insensitive per RFC 7230;
// the old two-spelling search 400'd real clients that send e.g. CONTENT-LENGTH)
static size_t content_length_ci(const std::string &req) {
	std::string low;
	low.reserve(req.size());
	size_t hdr_end = req.find("\r\n\r\n");
	for(size_t i = 0; i < (hdr_end == std::string::npos ? req.size() : hdr_end); i++) {
		low += (char)tolower((unsigned char)req[i]);
	}
	size_t pos = low.find("content-length:");
	if(pos == std::string::npos) {
		return 0;
	}
	return strtoul(req.c_str() + pos + 15, nullptr, 10);
}

static std::map<std::string, std::string> parse_query(const std::string &q) {
	std::map<std::string, std::string> kv;
	size_t p = 0;
	while(p < q.size()) {
		size_t amp = q.find('&', p);
		if(amp == std::string::npos) {
			amp = q.size();
		}
		std::string pair = q.substr(p, amp - p);
		size_t eq = pair.find('=');
		if(eq != std::string::npos) {
			kv[pair.substr(0, eq)] = pair.substr(eq + 1);
		}
		p = amp + 1;
	}
	return kv;
}

// returns false when a key was rejected by the board TX policy (the offending key keeps its
// previous value, g_policy_err says why; everything else in the request still applies)
static bool apply_set(const std::map<std::string, std::string> &kv) {
	std::lock_guard<std::mutex> lk(g_mtx);
	bool ok = true;
	for(auto &p : kv) {
		const std::string &k = p.first;
		const std::string &v = p.second;
		if(k == "tx") {
			int want = atoi(v.c_str());
			if(want && g_tx_policy == VSG_TXPOL_NONE) {
				ok = false;
				g_policy_err = "tx forbidden by board policy (tx_policy none)";
			} else if(want && g_tx_policy == VSG_TXPOL_EMBED) {
				ok = false;
				g_policy_err = "tx forbidden: board policy is embed-only, but the Lime FE has no embed TX leg - any TX drives the SMA (#68)";
			} else {
				g_cfg.tx = want;
			}
		} else if(k == "mode") {
			g_cfg.mode = v;
		} else if(k == "rate") {
			// "auto"/0 = transparent rate (the default); numeric = manual (advanced). Manual
			// rates below the positional-window floor can never place -> auto.
			uint64_t r = strtoull(v.c_str(), nullptr, 10);
			if(v == "auto" || r == 0) {
				g_cfg.rate_auto = 1;
			} else if(r < VSG_RATE_MANUAL_MIN) {
				g_cfg.rate_auto = 1;
				ok = false;	// keeps the message alive in last_error (ok-path clears it)
				g_policy_err = "rates under 12.5 MS/s cannot place in the TX window - using auto rate (set bandwidth instead)";
			} else {
				g_cfg.rate = r;
				g_cfg.rate_auto = 0;
			}
		} else if(k == "freq") {
			g_cfg.freq = (int64_t)strtod(v.c_str(), nullptr);
		} else if(k == "power") {
			g_cfg.power = atoi(v.c_str());
		} else if(k == "txpath") {
			if(v == "embed") {
				ok = false;
				g_policy_err = "txpath embed rejected: the Lime FE has no embed TX leg (netlist: the only TX egress is the SMA, #68)";
			} else {
				g_cfg.txpath = v;
			}
		} else if(k == "level") {
			g_cfg.level_db = strtod(v.c_str(), nullptr);
		} else if(k == "dbm") {
			if(v == "null" || v == "off") {
				g_cfg.dbm = NAN;
				g_dbm_achieved = NAN;
			} else {
				g_cfg.dbm = strtod(v.c_str(), nullptr);
			}
		} else if(k == "offset") {
			if(v == "auto") {
				g_cfg.offset_auto = 1;
			} else {
				g_cfg.offset_auto = 0;
				g_cfg.offset_hz = strtod(v.c_str(), nullptr);
			}
		} else if(k == "am_shape") {
			g_cfg.am_shape = v;
		} else if(k == "am_rate") {
			g_cfg.am_rate_hz = strtod(v.c_str(), nullptr);
		} else if(k == "am_depth") {
			g_cfg.am_depth = strtod(v.c_str(), nullptr);
		} else if(k == "fm_rate") {
			g_cfg.fm_rate_hz = strtod(v.c_str(), nullptr);
		} else if(k == "fm_dev") {
			g_cfg.fm_dev_hz = strtod(v.c_str(), nullptr);
		} else if(k == "pulse_w") {
			g_cfg.pulse_w_us = strtod(v.c_str(), nullptr);
		} else if(k == "pulse_p") {
			g_cfg.pulse_p_us = strtod(v.c_str(), nullptr);
		} else if(k == "mt_tones") {
			g_cfg.mt_tones = atoi(v.c_str());
		} else if(k == "mt_space") {
			g_cfg.mt_space_hz = strtod(v.c_str(), nullptr);
		} else if(k == "sweep_span") {
			g_cfg.sweep_span_hz = strtod(v.c_str(), nullptr);
		} else if(k == "sweep_time") {
			g_cfg.sweep_time_ms = strtod(v.c_str(), nullptr);
		} else if(k == "awgn_bw_hz") {
			g_cfg.awgn_bw_hz = strtod(v.c_str(), nullptr);
		} else if(k == "awgn_bw") {
			// legacy key: pre-07-13 presets carry a fraction of the DAC rate; >1 = Hz
			double d = strtod(v.c_str(), nullptr);
			g_cfg.awgn_bw_hz = (d <= 1.0) ? d * 25e6 : d;
		} else if(k == "symrate") {
			g_cfg.symrate = strtod(v.c_str(), nullptr);
		} else if(k == "fsk_symrate") {
			g_cfg.fsk_symrate = strtod(v.c_str(), nullptr);
		} else if(k == "ofdm_bw_hz") {
			g_cfg.ofdm_bw_hz = strtod(v.c_str(), nullptr);
		} else if(k == "const") {
			g_cfg.constname = v;
		} else if(k == "alpha") {
			g_cfg.alpha = strtod(v.c_str(), nullptr);
		} else if(k == "span") {
			g_cfg.span = atoi(v.c_str());
		} else if(k == "sps") {
			g_cfg.sps = atoi(v.c_str());
		} else if(k == "diff") {
			g_cfg.diffenc = atoi(v.c_str());
		} else if(k == "oqpsk") {
			g_cfg.oqpsk = atoi(v.c_str());
		} else if(k == "fsk_bps") {
			g_cfg.fsk_bps = atoi(v.c_str());
		} else if(k == "fsk_h") {
			g_cfg.fsk_h = strtod(v.c_str(), nullptr);
		} else if(k == "fsk_bt") {
			g_cfg.fsk_bt = strtod(v.c_str(), nullptr);
		} else if(k == "fsk_sps") {
			g_cfg.fsk_sps = atoi(v.c_str());
		} else if(k == "ofdm_nfft") {
			g_cfg.ofdm_nfft = atoi(v.c_str());
		} else if(k == "ofdm_cp") {
			g_cfg.ofdm_cp = atoi(v.c_str());
		} else if(k == "ofdm_win") {
			g_cfg.ofdm_win = atoi(v.c_str());
		} else if(k == "ofdm_nsc") {
			g_cfg.ofdm_nsc = atoi(v.c_str());
		} else if(k == "ofdm_bps") {
			g_cfg.ofdm_bps = atoi(v.c_str());
		} else if(k == "ofdm_pilot") {
			g_cfg.ofdm_pilot = atoi(v.c_str());
		} else if(k == "ble_ch") {
			int ch = atoi(v.c_str());
			g_cfg.ble_ch = (ch == 38 || ch == 39) ? ch : 37;
		} else if(k == "ble_name") {
			// URL-decoded, then kept JSON/query-safe: printable ASCII minus quote/backslash, <= 20 chars
			std::string nm = url_decode(v);
			std::string out;
			for(char ch : nm) {
				if((unsigned char)ch >= 0x20 && (unsigned char)ch < 0x7F && ch != '"' && ch != '\\') {
					out += ch;
				}
			}
			if(out.size() > 20) {
				out.resize(20);
			}
			g_cfg.ble_name = out.empty() ? "RFNM VSG" : out;
		} else if(k == "ble_interval_ms") {
			int iv = atoi(v.c_str());
			g_cfg.ble_interval_ms = iv < 20 ? 20 : (iv > 10240 ? 10240 : iv);
		} else if(k == "arb_rate") {
			g_cfg.arb_rate = strtod(v.c_str(), nullptr);
		} else if(k == "seed") {
			g_cfg.seed = (uint32_t)strtoul(v.c_str(), nullptr, 0);
		} else if(k == "imp_iqgain") {
			g_cfg.imp_iqgain = strtod(v.c_str(), nullptr);
		} else if(k == "imp_iqphase") {
			g_cfg.imp_iqphase = strtod(v.c_str(), nullptr);
		} else if(k == "imp_dci") {
			g_cfg.imp_dci = atoi(v.c_str());
		} else if(k == "imp_dcq") {
			g_cfg.imp_dcq = atoi(v.c_str());
		} else if(k == "imp_conj") {
			g_cfg.imp_conj = atoi(v.c_str());
		} else if(k == "cn_on") {
			g_cfg.cn_on = atoi(v.c_str());
		} else if(k == "cn_db") {
			g_cfg.cn_db = strtod(v.c_str(), nullptr);
		} else if(k == "pn_dbc") {
			double d = strtod(v.c_str(), nullptr);
			g_cfg.pn_dbc = (d == 0.0) ? 0.0 : (d < -80.0 ? -80.0 : (d > -20.0 ? -20.0 : d));
		} else if(k == "pn_bw_hz") {
			double bw = strtod(v.c_str(), nullptr);
			g_cfg.pn_bw_hz = bw < 100.0 ? 100.0 : (bw > 1e6 ? 1e6 : bw);
		} else if(k == "monitor") {
			g_cfg.monitor = atoi(v.c_str());
		} else if(k == "mon_gain") {
			g_cfg.mon_gain = atoi(v.c_str());
		} else if(k == "mon_path") {
			g_cfg.mon_path = v;
		}
	}
	if(ok) {
		g_policy_err.clear();
	}
	// dbm alias: forward as the device power knob (dBm-engine boards resolve it in the
	// driver; level untouched - the -6 dBFS reference drive is the dBm contract)
	if(!std::isnan(g_cfg.dbm)) {
		int p = (int)lround(g_cfg.dbm);
		if(p > 127) { p = 127; }
		if(p < -128) { p = -128; }
		g_cfg.power = (int8_t)p;
		g_dbm_achieved = p;
	}
	g_cfg_ver++;
	// autosave (tx excluded so a reboot never starts transmitting)
	FILE *f = fopen(LAST_CFG, "w");
	if(f) {
		std::string q = cfg_to_query(g_cfg);
		fwrite(q.data(), 1, q.size(), f);
		fclose(f);
	}
	return ok;
}

static std::string status_json(void) {
	std::lock_guard<std::mutex> lk(g_mtx);
	char buf[4096];
	uint64_t usb_free = 0;
	std::string err = get_err();
	// pump-stall detector: when kernel placement freezes (arm lottery / stream-state bounce)
	// tx_qbuf blocks INSIDE librfnm, so the pump thread cannot report anything - detect the
	// freeze from here (status polls at 1 Hz) and say so instead of showing a green dead TX
	{
		static uint64_t last_bufs = 0;
		static time_t last_change = 0;
		static time_t arm_since = 0;
		time_t now = time(nullptr);
		uint64_t b = g_bufs.load();
		if(b != last_bufs || !g_cfg.tx || !g_running.load()) {
			last_bufs = b;
			last_change = now;
		} else if(last_change && now - last_change > 8 && err.empty()) {
			err = "TX pump stalled (kernel placement frozen) - self-heal pending";
		}
		// arming-stuck: tx requested but the engine never reached running (e.g. a starved
		// render, a hung device open) — anything silent in the arm path lands here
		if(g_cfg.tx && !g_running.load()) {
			if(!arm_since) {
				arm_since = now;
			} else if(now - arm_since > 15 && err.empty()) {
				err = "TX enabled but the stream never armed (render/apply stuck) - restart rfnm-vsg if this persists";
			}
		} else {
			arm_since = 0;
		}
	}
	uint32_t arb_len = g_arb ? (uint32_t)(g_arb->size() / 2) : 0;
	struct vsg_rate_plan pl;
	resolve_plan(g_cfg, &pl);
	char dbms[20], dbma[20];
	if(std::isnan(g_cfg.dbm)) {
		snprintf(dbms, sizeof(dbms), "null");
	} else {
		snprintf(dbms, sizeof(dbms), "%.1f", g_cfg.dbm);
	}
	if(std::isnan(g_dbm_achieved)) {
		snprintf(dbma, sizeof(dbma), "null");
	} else {
		snprintf(dbma, sizeof(dbma), "%.1f", g_dbm_achieved);
	}
	const char *qec_st;
	char qec_why[160];
	double qec_lo, qec_img;
	int qec_runs;
	{
		// lock order g_mtx -> g_qec_mtx (the qec loop never takes them nested the other way)
		std::lock_guard<std::mutex> qlk(g_qec_mtx);
		qec_st = g_qec.state == 1 ? "converging" : (g_qec.state == 2 ? "tracking" : (g_qec.state == 3 ? "blocked" : "waiting"));
		snprintf(qec_why, sizeof(qec_why), "%s", g_qec.why);	// fixed ASCII messages, JSON-safe
		qec_lo = g_qec.lo_now;
		qec_img = g_qec.img_now;
		qec_runs = g_qec.runs;
	}
	snprintf(buf, sizeof(buf),
		"{\"cfg_ver\":%u,\"applied_ver\":%u,\"tx\":%d,\"running\":%d,\"mode\":\"%s\",\"rate\":%llu,\"rate_auto\":%d,\"fs_int\":%.1f,\"interp\":%u,\"sps_eff\":%u,\"sym_eff\":%.1f,\"plan_bw\":%.0f,\"plan_note\":\"%s\",\"freq\":%lld,\"power\":%d,\"power_min\":%d,\"power_max\":%d,\"txpath\":\"%s\","
		"\"board\":\"%s\",\"tx_policy\":\"%s\",\"txpath_locked\":%s,\"last_error\":\"%s\","
		"\"level_db\":%.1f,\"offset_hz\":%.0f,\"offset_auto\":%d,\"lo_hz\":%lld,\"dbm\":%s,\"dbm_achieved\":%s,\"cal_serial\":\"%s\","
		"\"mon_reads\":%llu,\"mon_timeouts\":%llu,\"mon_samples\":%llu,\"mon_sentinels\":%llu,\"mon_frames\":%llu,\"mon_gaps\":%llu,\"mon_active\":%d,\"mon_avail\":%d,\"mon_sick\":%d,"
		"\"qec\":\"%s\",\"qec_why\":\"%s\",\"qec_lo_dbc\":%.1f,\"qec_img_dbc\":%.1f,\"qec_runs\":%d,"
		"\"msps\":%.2f,\"bufs\":%llu,\"stalls\":%llu,\"heals\":%u,\"pos_placed\":%u,\"pos_dropped\":%u,\"looped\":%d,\"rendering\":%d,\"ring_rms_ddb\":%d,\"ring_peak\":%d,\"ring_exact\":%d,"
		"\"preview_ver\":%u,\"preview_rx_ver\":%u,\"arb_rate\":%.0f,\"usb\":%d,\"usb_free_gb\":%llu,"
		"\"arb_len\":%u,\"err\":\"%s\",\"preset_last\":\"%s\","
		"\"imp_iqgain\":%.2f,\"imp_iqphase\":%.2f,\"imp_dci\":%d,\"imp_dcq\":%d,\"imp_conj\":%d,\"cn_on\":%d,\"cn_db\":%.1f,\"pn_dbc\":%.1f,\"pn_bw_hz\":%.0f,"
		"\"monitor\":%d,\"mon_gain\":%d,\"mon_path\":\"%s\","
		"\"am_shape\":\"%s\",\"am_rate_hz\":%.1f,\"am_depth\":%.0f,\"fm_rate_hz\":%.1f,\"fm_dev_hz\":%.0f,"
		"\"pulse_w_us\":%.1f,\"pulse_p_us\":%.1f,\"mt_tones\":%d,\"mt_space_hz\":%.0f,"
		"\"sweep_span_hz\":%.0f,\"sweep_time_ms\":%.2f,\"awgn_bw_hz\":%.0f,"
		"\"const\":\"%s\",\"alpha\":%.2f,\"span\":%d,\"sps\":%d,\"symrate\":%.1f,\"diff\":%d,\"oqpsk\":%d,"
		"\"fsk_bps\":%d,\"fsk_h\":%.3f,\"fsk_bt\":%.2f,\"fsk_sps\":%d,\"fsk_symrate\":%.1f,"
		"\"ofdm_nfft\":%d,\"ofdm_cp\":%d,\"ofdm_win\":%d,\"ofdm_nsc\":%d,\"ofdm_bps\":%d,\"ofdm_pilot\":%d,\"ofdm_bw_hz\":%.0f,"
		"\"ble_ch\":%d,\"ble_name\":\"%s\",\"ble_interval_ms\":%d}",
		g_cfg_ver.load(), g_applied_ver.load(), g_cfg.tx, g_running.load(), g_cfg.mode.c_str(), (unsigned long long)pl.fs, g_cfg.rate_auto,
		pl.fs_int, pl.m1 * pl.m2, pl.sps, pl.sym_eff, pl.bw, pl.note, (long long)g_cfg.freq, g_cfg.power, g_pwr_min.load(), g_pwr_max.load(), g_cfg.txpath.c_str(),
		g_board_name, vsg_tx_policy_str(g_tx_policy), g_tx_policy == VSG_TXPOL_EMBED ? "true" : "false", g_policy_err.c_str(),
		g_cfg.level_db, g_cfg.offset_hz, g_cfg.offset_auto,
		(long long)(g_cfg.freq - (int64_t)llround(g_cfg.offset_hz)), dbms, dbma, "",
		(unsigned long long)g_mon_reads.load(), (unsigned long long)g_mon_timeouts.load(), (unsigned long long)g_mon_samples.load(),
		(unsigned long long)g_mon_sentinels.load(), (unsigned long long)g_mon_frames.load(), (unsigned long long)g_mon_gaps.load(), g_mon_active.load(),
			!mon_denied(pl.fs), g_mon_sick.load(), qec_st, qec_why, qec_lo, qec_img, qec_runs,
		g_msps.load(), (unsigned long long)g_bufs.load(), (unsigned long long)g_stalls.load(),
		g_heals.load(), g_pos_placed.load(), g_pos_late.load(),
		g_looped.load(), g_rendering.load(), g_ring_rms.load(), g_ring_peak.load(), g_ring_exact.load(),
		g_preview_ver.load(), g_preview_rx_ver.load(), g_cfg.arb_rate, usb_ok(&usb_free), (unsigned long long)(usb_free >> 30),
		arb_len, err.c_str(), g_preset_last.c_str(),
		g_cfg.imp_iqgain, g_cfg.imp_iqphase, g_cfg.imp_dci, g_cfg.imp_dcq, g_cfg.imp_conj, g_cfg.cn_on, g_cfg.cn_db, g_cfg.pn_dbc, g_cfg.pn_bw_hz,
		g_cfg.monitor, g_cfg.mon_gain, g_cfg.mon_path.c_str(),
		g_cfg.am_shape.c_str(), g_cfg.am_rate_hz, g_cfg.am_depth, g_cfg.fm_rate_hz, g_cfg.fm_dev_hz,
		g_cfg.pulse_w_us, g_cfg.pulse_p_us, g_cfg.mt_tones, g_cfg.mt_space_hz,
		g_cfg.sweep_span_hz, g_cfg.sweep_time_ms, g_cfg.awgn_bw_hz,
		g_cfg.constname.c_str(), g_cfg.alpha, g_cfg.span, g_cfg.sps, g_cfg.symrate, g_cfg.diffenc, g_cfg.oqpsk,
		g_cfg.fsk_bps, g_cfg.fsk_h, g_cfg.fsk_bt, g_cfg.fsk_sps, g_cfg.fsk_symrate,
		g_cfg.ofdm_nfft, g_cfg.ofdm_cp, g_cfg.ofdm_win, g_cfg.ofdm_nsc, g_cfg.ofdm_bps, g_cfg.ofdm_pilot, g_cfg.ofdm_bw_hz,
		g_cfg.ble_ch, g_cfg.ble_name.c_str(), g_cfg.ble_interval_ms);
	return buf;
}

static std::string preview_json(int rx, int time_domain) {
	std::lock_guard<std::mutex> lk(g_prev_mtx);
	std::string body;
	char t[24];
	if(time_domain) {
		body = "{\"ver\":" + std::to_string(g_preview_ver.load()) + ",\"rate\":" + std::to_string(g_preview_rate.load()) + ",\"domain\":\"time\",\"env\":[";
		for(size_t i = 0; i < g_preview_td.size(); i++) {
			snprintf(t, sizeof(t), "%.1f%s", g_preview_td[i], i + 1 < g_preview_td.size() ? "," : "");
			body += t;
		}
	} else {
		const std::vector<float> &src = rx ? g_preview_rx : g_preview;
		uint32_t ver = rx ? g_preview_rx_ver.load() : g_preview_ver.load();
		long long fc = (long long)g_cfg.freq;	// unlocked read - same convention as status_json
		body = "{\"ver\":" + std::to_string(ver) + ",\"rate\":" + std::to_string(g_preview_rate.load()) +
			",\"center_hz\":" + std::to_string(fc) + ",\"src\":\"" + (rx ? "rx" : "tx") + "\",\"db\":[";
		for(size_t i = 0; i < src.size(); i++) {
			snprintf(t, sizeof(t), "%.1f%s", src[i], i + 1 < src.size() ? "," : "");
			body += t;
		}
	}
	body += "]}";
	return body;
}

static std::string selftest_run(void) {
	// concurrent TX+RX self-check: needs TX streaming in the monitor-capable rate window
	struct vsg_cfg c;
	{
		std::lock_guard<std::mutex> lk(g_mtx);
		c = g_cfg;
	}
	if(!c.tx || !g_running.load()) {
		return "{\"err\":\"enable TX first\"}";
	}
	struct vsg_rate_plan pl;
	resolve_plan(c, &pl);
	// no rate table here (driver owns duplex validity): only refuse when the driver
	// already refused duplex at this rate for this config; otherwise try - a failed
	// monitor start lands on the honest "no RX capture" verdict below
	if(mon_denied(pl.fs)) {
		return "{\"err\":\"monitor unavailable: driver refused a duplex plan at this rate\"}";
	}
	int was_on = c.monitor;
	uint32_t rx0 = g_preview_rx_ver.load();
	if(!was_on) {
		apply_set({ { "monitor", "1" } });
	}
	// wait for a fresh RX capture
	for(int i = 0; i < 80 && g_preview_rx_ver.load() == rx0; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
	}
	std::string out;
	{
		std::lock_guard<std::mutex> lk(g_prev_mtx);
		if(g_preview_rx_ver.load() == rx0 || g_preview_rx.size() != 512 || g_preview.size() != 512) {
			out = "{\"err\":\"no RX capture (monitor did not start - driver/firmware concurrency unvalidated)\"}";
		} else {
			// compare shapes: median-referenced, correlation over the TX-occupied bins
			std::vector<float> tx = g_preview;
			std::vector<float> rx = g_preview_rx;
			std::vector<float> ts = tx;
			std::vector<float> rss = rx;
			std::nth_element(ts.begin(), ts.begin() + 256, ts.end());
			std::nth_element(rss.begin(), rss.begin() + 256, rss.end());
			float tmed = ts[256];
			float rmed = rss[256];
			double sxy = 0, sxx = 0, syy = 0;
			int n = 0;
			float rx_peak = -300;
			for(int i = 0; i < 512; i++) {
				if(rx[i] - rmed > rx_peak) {
					rx_peak = rx[i] - rmed;
				}
				if(tx[i] - tmed > 6.0f) {
					double a = tx[i] - tmed;
					double b = rx[i] - rmed;
					sxy += a * b;
					sxx += a * a;
					syy += b * b;
					n++;
				}
			}
			double r = (n > 4 && sxx > 0 && syy > 0) ? sxy / sqrt(sxx * syy) : 0.0;
			double corr_db = -10.0 * log10(1.0 - r + 1e-6);
			char b[220];
			snprintf(b, sizeof(b), "{\"ok\":1,\"rx_peak_db\":%.1f,\"corr\":%.3f,\"corr_db\":%.1f,\"bins\":%d,"
				"\"note\":\"RX rides TX leakage (RX FE muted while TX active): shape match matters, absolute level does not\"}",
				rx_peak, r, corr_db, n);
			out = b;
		}
	}
	if(!was_on) {
		apply_set({ { "monitor", "0" } });
	}
	return out;
}

static void http_client(int fd) {
	std::string req;
	char buf[8192];
	while(req.find("\r\n\r\n") == std::string::npos) {
		ssize_t r = recv(fd, buf, sizeof(buf), 0);
		if(r <= 0) {
			close(fd);
			return;
		}
		req.append(buf, (size_t)r);
		if(req.size() > 1 << 20) {
			close(fd);
			return;
		}
	}
	size_t hdr_end = req.find("\r\n\r\n") + 4;
	size_t sp1 = req.find(' ');
	size_t sp2 = req.find(' ', sp1 + 1);
	std::string method = req.substr(0, sp1);
	std::string uri = req.substr(sp1 + 1, sp2 - sp1 - 1);
	std::string path = uri;
	std::string query;
	size_t qm = uri.find('?');
	if(qm != std::string::npos) {
		path = uri.substr(0, qm);
		query = uri.substr(qm + 1);
	}

	std::string body;
	int code = 200;

	if(path == "/status") {
		body = status_json();
	} else if(path == "/signal") {
		// /signal = TX render + live RX monitor (fc-centered).
		// Deliberately NOT "/spectrum" - that name belongs to the RTSA app
		auto kv = parse_query(query);
		body = preview_json(kv.count("src") && kv["src"] == "rx", kv.count("domain") && kv["domain"] == "time");
	} else if(path == "/constellation") {
		std::lock_guard<std::mutex> lk(g_const_mtx);
		body = "{\"n\":" + std::to_string(g_const.size() / 2) + ",\"iq\":[";
		char t[24];
		for(size_t i = 0; i < g_const.size(); i++) {
			snprintf(t, sizeof(t), "%.4f%s", g_const[i], i + 1 < g_const.size() ? "," : "");
			body += t;
		}
		body += "]}";
	} else if(path == "/config" && method == "GET") {
		body = cfg_json();
	} else if(path == "/config" && method == "PUT") {
		size_t cl = content_length_ci(req);
		if(cl == 0 || cl > 65536) {
			code = 400;
			body = "{\"err\":\"bad length\"}";
		} else {
			std::string data = req.substr(hdr_end);
			while(data.size() < cl) {
				ssize_t r = recv(fd, buf, sizeof(buf), 0);
				if(r <= 0) {
					break;
				}
				data.append(buf, (size_t)r);
			}
			std::map<std::string, std::string> kv;
			std::string perr;
			if(data.size() != cl) {
				code = 400;
				body = "{\"err\":\"short body\"}";
			} else if(!config_from_json(data, kv, perr)) {
				code = 400;
				body = "{\"err\":\"" + perr + "\"}";
			} else {
				if(!apply_set(kv)) {
					code = 403;	// refused keys kept previous values; the document's last_error says why
				}
				body = cfg_json();	// symmetric RMW: the reply IS the full post-apply document
			}
		}
	} else if(path == "/qec" && method == "POST") {
		if(!g_running.load() || !g_mon_active.load()) {
			code = 409;
			body = "{\"err\":\"needs TX running with the monitor active\"}";
		} else {
			g_qec_force = 1;	// the loop picks it up within ~1 s and converges from zero
			body = "{\"ok\":1,\"state\":\"forced\"}";
		}
	} else if(path == "/qec") {
		std::lock_guard<std::mutex> lk(g_qec_mtx);
		const char *st = g_qec.state == 1 ? "converging" : (g_qec.state == 2 ? "tracking" : (g_qec.state == 3 ? "blocked" : "waiting"));
		char qb[760];
		snprintf(qb, sizeof(qb),
			"{\"state\":\"%s\",\"why\":\"%s\",\"lo_dbc\":%.1f,\"img_dbc\":%.1f,\"tone_db\":%.1f,\"floor_dbc\":%.1f,"
			"\"lo_dbc_before\":%.1f,\"lo_dbc_after\":%.1f,\"img_dbc_before\":%.1f,\"img_dbc_after\":%.1f,"
			"\"lo_skipped\":%d,\"img_skipped\":%d,\"flip\":%d,\"imp_dci\":%d,\"imp_dcq\":%d,\"imp_iqgain\":%.2f,\"imp_iqphase\":%.2f,"
			"\"runs\":%d,\"at\":%lld,\"track_at\":%lld}",
			st, g_qec.why, g_qec.lo_now, g_qec.img_now, g_qec.tone_db, g_qec.floor_dbc,
			g_qec.lo_before, g_qec.lo_after, g_qec.img_before, g_qec.img_after,
			g_qec.lo_skipped, g_qec.img_skipped, g_qec.flip, g_qec.dci, g_qec.dcq, g_qec.iqgain, g_qec.iqphase,
			g_qec.runs, (long long)g_qec.at, (long long)g_qec.track_at);
		body = qb;
	} else if(path == "/api") {
		body = "{\"app\":\"vsg\",\"api_version\":1,\"endpoints\":["
			"{\"method\":\"GET\",\"path\":\"/api\",\"desc\":\"this self-description\"},"
			"{\"method\":\"GET\",\"path\":\"/config\",\"desc\":\"the config document (flat /set vocabulary + meta)\"},"
			"{\"method\":\"PUT\",\"path\":\"/config\",\"desc\":\"partial-merge apply; reply = post-apply document; 403 = policy-refused key\"},"
			"{\"method\":\"GET\",\"path\":\"/status\",\"desc\":\"1 Hz health blob\"},"
			"{\"method\":\"GET\",\"path\":\"/constellation\",\"desc\":\"IQ scatter\"},"
			"{\"method\":\"GET\",\"path\":\"/presets\",\"desc\":\"preset list\"},"
			"{\"method\":\"GET\",\"path\":\"/preset\",\"desc\":\"?op=save|load|del&name=\"},"
			"{\"method\":\"GET\",\"path\":\"/files\",\"desc\":\"USB IQ files\"},"
			"{\"method\":\"GET\",\"path\":\"/play\",\"desc\":\"?file= play IQ from USB\"},"
			"{\"method\":\"GET\",\"path\":\"/signal\",\"desc\":\"signal view: TX render (src=tx) or live RX monitor (src=rx), fc-centered;\"},"
			"{\"method\":\"GET\",\"path\":\"/qec\",\"desc\":\"autonomous TX QEC loop state (converges + tracks whenever TX runs with the monitor)\"},"
			"{\"method\":\"POST\",\"path\":\"/qec\",\"desc\":\"force a from-zero QEC re-null now (never required; the loop is autonomous)\"},"
			"{\"method\":\"GET\",\"path\":\"/selftest\",\"desc\":\"DSP selftest\"},"
			"{\"method\":\"POST\",\"path\":\"/arb\",\"desc\":\"raw IQ upload cs16|cf32, <=512 MB, ?file_rate=\"}]}";
	} else if(path == "/selftest") {
		body = selftest_run();
	} else if(path == "/presets") {
		body = "{\"presets\":[";
		DIR *d = opendir(PRESET_DIR);
		int first = 1;
		if(d) {
			struct dirent *e;
			while((e = readdir(d))) {
				std::string n = e->d_name;
				if(n.size() < 4 || n.substr(n.size() - 3) != ".qs") {
					continue;
				}
				if(!first) {
					body += ",";
				}
				first = 0;
				body += "\"" + n.substr(0, n.size() - 3) + "\"";
			}
			closedir(d);
		}
		std::string last;
		{
			std::lock_guard<std::mutex> lk(g_mtx);
			last = g_preset_last;
		}
		body += "],\"last\":\"" + last + "\"}";
	} else if(path == "/preset") {
		auto kv = parse_query(query);
		std::string op = kv.count("op") ? kv["op"] : "";
		std::string name = sanitize_name(kv.count("name") ? kv["name"] : "");
		std::string file = std::string(PRESET_DIR) + "/" + name + ".qs";
		if(name.empty()) {
			code = 400;
			body = "{\"err\":\"bad name\"}";
		} else if(op == "save") {
			std::string q;
			{
				std::lock_guard<std::mutex> lk(g_mtx);
				q = cfg_to_query(g_cfg);
				g_preset_last = name;
			}
			FILE *f = fopen(file.c_str(), "w");
			if(f) {
				fwrite(q.data(), 1, q.size(), f);
				fclose(f);
				body = "{\"ok\":1}";
			} else {
				code = 500;
				body = "{\"err\":\"write failed\"}";
			}
		} else if(op == "load") {
			FILE *f = fopen(file.c_str(), "r");
			if(!f) {
				code = 404;
				body = "{\"err\":\"not found\"}";
			} else {
				char qb[2048];
				size_t n = fread(qb, 1, sizeof(qb) - 1, f);
				fclose(f);
				qb[n] = 0;
				auto pk = parse_query(qb);
				pk["tx"] = "0";	// loading a preset never starts TX by itself
				apply_set(pk);
				{
					std::lock_guard<std::mutex> lk(g_mtx);
					g_preset_last = name;
				}
				body = "{\"ok\":1}";
			}
		} else if(op == "del") {
			body = unlink(file.c_str()) ? "{\"err\":\"not found\"}" : "{\"ok\":1}";
		} else {
			code = 400;
			body = "{\"err\":\"bad op\"}";
		}
	} else if(path == "/files") {
		uint64_t freeb = 0;
		body = "{\"usb\":" + std::to_string(usb_ok(&freeb)) + ",\"free_gb\":" + std::to_string(freeb >> 30) + ",\"files\":[";
		DIR *d = opendir(USB_DIR);
		if(d) {
			struct dirent *e;
			int first = 1;
			while((e = readdir(d))) {
				std::string n = e->d_name;
				if(n.size() < 5 || n[0] == '.') {
					continue;
				}
				std::string ext = n.substr(n.rfind('.') == std::string::npos ? n.size() : n.rfind('.'));
				if(ext != ".cs16" && ext != ".cf32") {
					continue;
				}
				struct stat st;
				if(stat((std::string(USB_DIR) + "/" + n).c_str(), &st)) {
					continue;
				}
				if(!first) {
					body += ",";
				}
				first = 0;
				struct stat ms;
				std::string meta = n.substr(0, n.size() - 5) + ".sigmf-meta";	// ext is .cs16/.cf32 (5 chars)
				int has_sigmf = stat((std::string(USB_DIR) + "/" + meta).c_str(), &ms) == 0 ? 1 : 0;
				body += "{\"name\":\"" + n + "\",\"bytes\":" + std::to_string((long long)st.st_size) +
					",\"sigmf\":" + std::to_string(has_sigmf) + "}";
			}
			closedir(d);
		}
		body += "]}";
	} else if(path == "/play") {
		auto kv = parse_query(query);
		std::string fn = kv.count("file") ? kv["file"] : "";
		if(fn.empty() || fn.find('/') != std::string::npos || fn.find("..") != std::string::npos) {
			code = 400;
			body = "{\"err\":\"bad file\"}";
		} else {
			std::string full = std::string(USB_DIR) + "/" + fn;
			FILE *f = fopen(full.c_str(), "rb");
			if(!f) {
				code = 404;
				body = "{\"err\":\"not found\"}";
			} else {
				fseek(f, 0, SEEK_END);
				long sz = ftell(f);
				fseek(f, 0, SEEK_SET);
				int is_f32 = fn.size() > 5 && fn.substr(fn.size() - 5) == ".cf32";
				if(sz <= 0 || sz > (long)(2ll << 30)) {
					code = 400;
					body = "{\"err\":\"size out of range (max 2 GB)\"}";
					fclose(f);
				} else {
					uint32_t nlen = is_f32 ? (uint32_t)(sz / 8) : (uint32_t)(sz / 4);
					auto nb = std::make_shared<std::vector<int16_t>>();
					int ok = 0;
					if(is_f32) {
						std::vector<float> raw((size_t)nlen * 2);
						if(fread(raw.data(), 8, nlen, f) == nlen) {
							nb->resize((size_t)nlen * 2);
							vsg_f32_to_cs16(raw.data(), nb->data(), 2 * nlen);
							ok = 1;
						}
					} else {
						nb->resize((size_t)nlen * 2);
						ok = fread(nb->data(), 4, nlen, f) == nlen;
					}
					fclose(f);
					if(!ok || !nlen) {
						code = 500;
						body = "{\"err\":\"read/convert failed\"}";
					} else {
						std::lock_guard<std::mutex> lk(g_mtx);
						g_arb = nb;
						g_arb_ver++;
						g_cfg.mode = "arb";
						if(kv.count("file_rate")) {
							g_cfg.arb_rate = strtod(kv["file_rate"].c_str(), nullptr);
						}
						g_cfg_ver++;
						body = "{\"ok\":1,\"arb_len\":" + std::to_string(nlen) + "}";
					}
				}
			}
		}
	} else if(path == "/arb" && method == "POST") {
		size_t cl = content_length_ci(req);
		if(cl == 0 || cl > 512ull * 1024 * 1024 || (cl & 3)) {
			code = 400;
			body = "{\"err\":\"bad length\"}";
		} else {
			std::string data = req.substr(hdr_end);
			data.reserve(cl);
			while(data.size() < cl) {
				ssize_t r = recv(fd, buf, sizeof(buf), 0);
				if(r <= 0) {
					break;
				}
				data.append(buf, (size_t)r);
			}
			if(data.size() != cl) {
				code = 400;
				body = "{\"err\":\"short body\"}";
			} else {
				auto kv = parse_query(query);
				int is_f32 = kv.count("fmt") && kv["fmt"] == "cf32";
				uint32_t nlen = is_f32 ? (uint32_t)(cl / 8) : (uint32_t)(cl / 4);
				auto nb = std::make_shared<std::vector<int16_t>>();
				nb->resize((size_t)nlen * 2);
				if(is_f32) {
					vsg_f32_to_cs16((const float *)data.data(), nb->data(), 2 * nlen);
				} else {
					memcpy(nb->data(), data.data(), cl);
				}
				std::lock_guard<std::mutex> lk(g_mtx);
				g_arb = nb;
				g_arb_ver++;
				g_cfg.mode = "arb";
				g_cfg_ver++;
				body = "{\"ok\":1,\"arb_len\":" + std::to_string(nlen) + "}";
			}
		}
	} else {
		code = 404;
		body = "{\"err\":\"not found\"}";
	}

	char hdr[256];
	snprintf(hdr, sizeof(hdr), "HTTP/1.1 %d OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
		code, body.size());
	send(fd, hdr, strlen(hdr), MSG_NOSIGNAL);
	send(fd, body.data(), body.size(), MSG_NOSIGNAL);
	close(fd);
}

int main(void) {
	signal(SIGPIPE, SIG_IGN);
	vsg_init();
	mkdir("/rfnm/vsg", 0755);
	mkdir(PRESET_DIR, 0755);

	// board TX policy first, so the LAST_CFG restore below already runs under it: a saved
	// txpath "embed" from an older build is rejected by apply_set and the sma_a default
	// stands (the Lime FE has no embed TX leg - #68); an embed-only policy refuses TX at
	// the tx key instead of pretending the path exists
	g_tx_policy = vsg_boardconf_parse(BOARD_CONF, g_board_name, sizeof(g_board_name));
	printf("vsgd: board %s, tx_policy %s\n", g_board_name, vsg_tx_policy_str(g_tx_policy));

	// factory TX calibration (absolute dBm at the SMA; scripts/calib_table.py --vsg)
	{
		printf("vsgd: dbm = pass-through to the device power knob (driver-side dBm engine; table resolver removed 2026-07-22)\n");
	}

	// restore the last configuration (tx stays off)
	{
		FILE *f = fopen(LAST_CFG, "r");
		if(f) {
			char qb[2048];
			size_t n = fread(qb, 1, sizeof(qb) - 1, f);
			fclose(f);
			qb[n] = 0;
			auto pk = parse_query(qb);
			pk["tx"] = "0";
			apply_set(pk);
		}
	}

	int lfd = socket(AF_INET, SOCK_STREAM, 0);
	int one = 1;
	setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr = {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = htons(VSGD_PORT);
	if(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) || listen(lfd, 32)) {
		perror("bind/listen");
		return 1;
	}
	printf("vsgd v2: listening on 127.0.0.1:%d\n", VSGD_PORT);

	std::thread rt(render_thread);
	std::thread tx(tx_thread);
	std::thread qt(qec_loop_body);	// autonomous TX QEC: converges + tracks whenever TX runs

	while(!g_shutdown) {
		int fd = accept(lfd, nullptr, nullptr);
		if(fd < 0) {
			continue;
		}
		struct timeval tv = { 30, 0 };
		setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		std::thread(http_client, fd).detach();	// uploads must not block status polls
	}
	qt.join();
	tx.join();
	rt.join();
	return 0;
}
