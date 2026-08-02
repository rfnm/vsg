// ring LPF-interpolation stage for vsgd's transparent-rate feature: integer-factor (2..16)
// upsampling of a finished seamless cs16 ring via K-R5 firinterp with windowed-sinc taps
// (Kaiser beta 8, 16 taps/phase: passband to 0.34*fs_in, stopband from 0.66*fs_in at ~-80 dB —
// covers the worst generator edge, digmod sps 2 alpha 0.35 = 0.3375*fs_in). The filter history
// is primed with the ring TAIL before the main pass, so the interpolated ring loops seam-free
// (LTI: state at output sample 0 equals the wrapped state). Factors > 16 cascade two stages.
#ifndef VSG_RINGINTERP_H
#define VSG_RINGINTERP_H

#include <cmath>
#include <cstring>
#include <vector>
#include "vsg.h"

static inline double vsg_kaiser_i0(double x) {
	double s = 1.0, t = 1.0;
	for(int k = 1; k < 32; k++) {
		t *= (x / (2.0 * k)) * (x / (2.0 * k));
		s += t;
		if(t < 1e-18 * s) {
			break;
		}
	}
	return s;
}

// one stage: buf/len (complex samples) replaced by the L-times-longer interpolated ring
static inline int vsg_ring_interp_stage(std::vector<int16_t> &buf, uint32_t &len, uint32_t L) {
	const uint32_t SPAN = 16;
	if(L < 2 || L > 16 || len < 2 * SPAN) {
		return -1;
	}
	const uint32_t ntaps = L * SPAN;
	std::vector<float> taps(ntaps);
	const double beta = 8.0;
	const double i0b = vsg_kaiser_i0(beta);
	const double ctr = (ntaps - 1) / 2.0;
	double sum = 0.0;
	for(uint32_t k = 0; k < ntaps; k++) {
		double x = ((double)k - ctr) / (double)L;	// input-sample units; cutoff = input Nyquist
		double s = (x == 0.0) ? 1.0 : sin(M_PI * x) / (M_PI * x);
		double r = ((double)k - ctr) / ctr;
		double w = vsg_kaiser_i0(beta * sqrt(1.0 - r * r)) / i0b;
		taps[k] = (float)(s * w);
		sum += taps[k];
	}
	for(uint32_t k = 0; k < ntaps; k++) {
		taps[k] = (float)(taps[k] * (double)L / sum);	// DC gain L (firdes convention: ~unity per phase)
	}
	struct vsg_firinterp f;
	memset(&f, 0, sizeof(f));
	const uint32_t CH = 65536;
	if(vsg_firinterp_init(&f, taps.data(), L, SPAN, 0, CH)) {
		return -1;
	}
	std::vector<int16_t> out;
	out.resize((size_t)len * L * 2);
	std::vector<int16_t> prime((size_t)SPAN * L * 2);
	vsg_firinterp_cc(&f, buf.data() + (size_t)(len - SPAN) * 2, SPAN, prime.data());	// tail primes the wrap
	for(uint32_t off = 0; off < len; off += CH) {
		uint32_t take = len - off > CH ? CH : len - off;
		vsg_firinterp_cc(&f, buf.data() + (size_t)off * 2, take, out.data() + (size_t)off * L * 2);
	}
	vsg_firinterp_free(&f);
	buf = std::move(out);
	len *= L;
	return 0;
}

static inline int vsg_ring_interp(std::vector<int16_t> &buf, uint32_t &len, uint32_t m1, uint32_t m2) {
	if(m1 > 1 && vsg_ring_interp_stage(buf, len, m1)) {
		return -1;
	}
	if(m2 > 1 && vsg_ring_interp_stage(buf, len, m2)) {
		return -1;
	}
	return 0;
}

#endif
