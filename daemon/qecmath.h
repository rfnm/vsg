// qecmath.h — TX QEC measurement + null-solver math (chip-LB monitor feedback; vsgd's
// autonomous QEC loop and the off-board tests share this one copy).
// Header-only and engine-agnostic: the measurement callback is pluggable, so vsgd feeds live
// monitor snapshots while tests/test_qec.cpp feeds synthesized playback — one copy of the math,
// proven off-board under qemu before it ever judges hardware.
//
// Spectral conventions (the monitor contract, vsgd.cpp "RX monitor" block):
// - The monitor RX LO is declared at (TX freq − fs/MON_LO_DIV), so in RX baseband the TX
//   carrier sits at +fs/MON_LO_DIV = exactly QEC_NFFT/MON_LO_DIV fine bins — away from the
//   receiver's own DC. Without the shift, TX LO leak and RX DC are the same bin: unmeasurable.
// - Lines (fine FFT bins, natural order, bin 0 = DC): LO leak at +SHIFT, tone at off+SHIFT,
//   image at −off+SHIFT. A conjugate-flipped stream mirrors all three; qec_flip_detect answers
//   empirically from the tone itself.
#pragma once
#include <atomic>
#include <functional>
#include <cmath>
#include <cstring>
#include "vsg.h"

#define QEC_NFFT 4096
#define QEC_LOG2N 12
#define MON_LO_DIV 32	// monitor RX LO offset divisor: fs/32 = QEC_NFFT/32 = 128 fine bins, exact at any fs
#define QEC_SHIFT_BINS (QEC_NFFT / MON_LO_DIV)

// averaged Hann power spectrum of n cs16 samples, natural bin order, linear power in acc[4096].
// nw windows spread evenly across the capture. Returns 0, or -1 on short input.
static inline int qec_spectrum(const int16_t *s, uint32_t n, int nw, double *acc) {
	if(!s || n < QEC_NFFT || nw < 1) {
		return -1;
	}
	static int16_t win[QEC_NFFT];
	static std::atomic<int> win_init{0};
	if(!win_init.exchange(1)) {
		for(int i = 0; i < QEC_NFFT; i++) {
			win[i] = (int16_t)lrint(16383.0 * 0.5 * (1.0 - cos(2.0 * M_PI * i / (QEC_NFFT - 1.0))));
		}
	}
	struct vsg_fft_plan pl;
	if(vsg_fft_init(&pl, QEC_LOG2N, 0)) {
		return -1;
	}
	memset(acc, 0, sizeof(double) * QEC_NFFT);
	int16_t wbuf[2 * QEC_NFFT];
	if((uint32_t)nw > n / QEC_NFFT) {
		nw = (int)(n / QEC_NFFT);
	}
	for(int w = 0; w < nw; w++) {
		uint32_t off = (nw > 1) ? (uint32_t)((uint64_t)w * (n - QEC_NFFT) / (nw - 1)) : 0;
		vsg_env_mul(s + (size_t)off * 2, win, wbuf, QEC_NFFT);
		int be = 0;
		vsg_fft_run(&pl, wbuf, &be);
		double sc = exp2(2.0 * be);
		for(int i = 0; i < QEC_NFFT; i++) {
			double re = wbuf[2 * i];
			double im = wbuf[2 * i + 1];
			acc[i] += (re * re + im * im) * sc;
		}
	}
	vsg_fft_free(&pl);
	for(int i = 0; i < QEC_NFFT; i++) {
		acc[i] /= (double)nw;
	}
	return 0;
}

// windowed line power (sum over ±half bins around bin), dB rel. the FFT's internal scale.
// Every level this file compares is measured through this one function — differences are dBc.
static inline double qec_win_db(const double *acc, int bin, int half) {
	double p = 0.0;
	for(int k = -half; k <= half; k++) {
		p += acc[(bin + k) & (QEC_NFFT - 1)];
	}
	return 10.0 * log10(p + 1e-12);
}

// window-equivalent floor: median per-bin power over bins far from the given lines, scaled to
// the same (2*half+1)-bin window so floor/line comparisons are like-for-like.
static inline double qec_floor_db(const double *acc, const int *lines, int nlines, int half) {
	double smp[64];
	int ns = 0;
	for(int i = 0; i < 64; i++) {
		int b = (i * (QEC_NFFT / 64) + QEC_NFFT / 128) & (QEC_NFFT - 1);
		int clear = 1;
		for(int l = 0; l < nlines; l++) {
			int d = (b - lines[l]) & (QEC_NFFT - 1);
			if(d > QEC_NFFT / 2) {
				d = QEC_NFFT - d;
			}
			if(d < 24) {
				clear = 0;
			}
		}
		if(clear) {
			smp[ns++] = acc[b];
		}
	}
	if(!ns) {
		return -300.0;
	}
	for(int i = 1; i < ns; i++) {
		double v = smp[i];
		int j = i - 1;
		while(j >= 0 && smp[j] > v) {
			smp[j + 1] = smp[j];
			j--;
		}
		smp[j + 1] = v;
	}
	return 10.0 * log10(smp[ns / 2] * (2 * half + 1) + 1e-12);
}

// fine bin of a baseband frequency (Hz, may be negative) at sample rate fs
static inline int qec_bin_of(double hz, double fs) {
	return (int)lrint(hz / fs * QEC_NFFT) & (QEC_NFFT - 1);
}

// empirical spectral-orientation check: is the (strong) tone at +off+shift or mirrored?
// Returns 1 = conjugate-flipped stream, 0 = natural, -1 = tone not measurable (gate: the
// stronger candidate must clear the floor by min_over_floor_db). acc from qec_spectrum.
static inline int qec_flip_detect(const double *acc, double off_hz, double fs, int half, double min_over_floor_db, double *tone_db_out) {
	double shift = fs / MON_LO_DIV;
	int b_nat = qec_bin_of(off_hz + shift, fs);
	int b_flip = qec_bin_of(-(off_hz + shift), fs);
	double p_nat = qec_win_db(acc, b_nat, half);
	double p_flip = qec_win_db(acc, b_flip, half);
	int lines[2] = { b_nat, b_flip };
	double floor_db = qec_floor_db(acc, lines, 2, half);
	double best = p_nat > p_flip ? p_nat : p_flip;
	if(tone_db_out) {
		*tone_db_out = best;
	}
	if(best < floor_db + min_over_floor_db) {
		return -1;
	}
	return p_flip > p_nat + 6.0 ? 1 : (p_nat >= p_flip + 6.0 ? 0 : -1);
}

// one descent axis: current value + geometric step schedule + clamps
struct qec_axis {
	double v;
	double step_hi;
	double step_lo;
	double lo_clamp;
	double hi_clamp;
};

static inline double qec_descend(const std::function<double(void)> &meas, const std::function<void(int, double)> &setv, struct qec_axis *ax, int nax, int rounds);

// full 2-axis null: analytic paraboloid jump, then a short fine descent. Both QEC legs are
// affine-field problems — LO leak field = analog_leak + k·(dci + j·dcq), image field =
// residual + k·(ε_gain + j·ε_phase) — so window POWER is a separable quadratic bowl with ONE
// global minimum: three probes per axis fit the parabola in LINEAR power and the vertex jump
// lands at the null from ANY start, including far outside a step schedule's total reach (the
// 2026-07-22 field stall: descent from stale trims whose schedule could travel ~1k DAC counts
// while the null had moved further). Per-axis verify: a jump that lands worse than the best
// probed point (floor-limited fit, measurement garbage) reverts before the next axis. The
// fine descent absorbs noise and residual curvature error. ax[].v = start (0 for from-zero),
// d[] = probe distance per axis, ax[].step_hi/lo = the fine schedule. Returns the final level.
static inline double qec_null2d(const std::function<double(void)> &meas, const std::function<void(int, double)> &setv, struct qec_axis *ax, const double *d, int rounds) {
	double pc = meas();
	double bp = pc;
	double bv[2] = { ax[0].v, ax[1].v };
	for(int a = 0; a < 2; a++) {
		double x2 = ax[a].v;
		double p2 = pc;
		double x1 = x2 - d[a] < ax[a].lo_clamp ? ax[a].lo_clamp : x2 - d[a];
		double x3 = x2 + d[a] > ax[a].hi_clamp ? ax[a].hi_clamp : x2 + d[a];
		setv(a, x1);
		double p1 = meas();
		setv(a, x3);
		double p3 = meas();
		if(p1 < bp) {
			bp = p1;
			bv[a] = x1;
			bv[1 - a] = ax[1 - a].v;
		}
		if(p3 < bp) {
			bp = p3;
			bv[a] = x3;
			bv[1 - a] = ax[1 - a].v;
		}
		// vertex of the parabola through the three probes in linear power (exact for a
		// quadratic bowl; the general form stays correct when a clamp made the probes asymmetric)
		double P1 = pow(10.0, p1 * 0.1), P2 = pow(10.0, p2 * 0.1), P3 = pow(10.0, p3 * 0.1);
		double curv = ((P3 - P2) / (x3 - x2) - (P2 - P1) / (x2 - x1)) / (x3 - x1);
		double vn;
		if(curv > 1e-30) {
			vn = 0.5 * (P1 * (x2 * x2 - x3 * x3) + P2 * (x3 * x3 - x1 * x1) + P3 * (x1 * x1 - x2 * x2)) /
				(P1 * (x2 - x3) + P2 * (x3 - x1) + P3 * (x1 - x2));
			if(vn < ax[a].lo_clamp) {
				vn = ax[a].lo_clamp;
			}
			if(vn > ax[a].hi_clamp) {
				vn = ax[a].hi_clamp;
			}
		} else {
			// no usable curvature (both legs at the measurement floor): best of the three
			vn = p1 < p2 ? (p1 < p3 ? x1 : x3) : (p3 < p2 ? x3 : x2);
		}
		setv(a, vn);
		ax[a].v = vn;
		pc = meas();
		if(pc > bp + 0.75) {
			setv(0, bv[0]);
			setv(1, bv[1]);
			ax[0].v = bv[0];
			ax[1].v = bv[1];
			pc = bp;
		} else if(pc < bp) {
			bp = pc;
			bv[0] = ax[0].v;
			bv[1] = ax[1].v;
		}
	}
	return qec_descend(meas, setv, ax, 2, rounds);
}

// coordinate parabolic descent: minimize meas() (a dB level; lower = better) over the axes.
// setv(axis, value) applies a candidate (the caller settles + re-measures inside meas()).
// Robust to measurement jitter: each axis step picks the best of {v0, v0-s, v0+s, parabola},
// never accepting a worse point than it measured. Returns the final measured level.
static inline double qec_descend(const std::function<double(void)> &meas, const std::function<void(int, double)> &setv, struct qec_axis *ax, int nax, int rounds) {
	double cur = meas();
	for(int r = 0; r < rounds; r++) {
		for(int a = 0; a < nax; a++) {
			double s = ax[a].step_hi * pow(ax[a].step_lo / ax[a].step_hi, rounds > 1 ? (double)r / (double)(rounds - 1) : 1.0);
			double v0 = ax[a].v;
			setv(a, v0 - s);
			double pm = meas();
			setv(a, v0 + s);
			double pp = meas();
			double den = pm - 2.0 * cur + pp;
			double vn = v0;
			if(den > 1e-9) {
				vn = v0 + 0.5 * s * (pm - pp) / den;
				double lim = 2.0 * s;
				if(vn > v0 + lim) {
					vn = v0 + lim;
				}
				if(vn < v0 - lim) {
					vn = v0 - lim;
				}
			}
			if(vn < ax[a].lo_clamp) {
				vn = ax[a].lo_clamp;
			}
			if(vn > ax[a].hi_clamp) {
				vn = ax[a].hi_clamp;
			}
			setv(a, vn);
			double pn = meas();
			double bv = vn, bp = pn;
			if(pm < bp) {
				bv = v0 - s;
				bp = pm;
			}
			if(pp < bp) {
				bv = v0 + s;
				bp = pp;
			}
			if(cur < bp) {
				bv = v0;
				bp = cur;
			}
			setv(a, bv);
			ax[a].v = bv;
			cur = bp;
		}
	}
	return cur;
}
