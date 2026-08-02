// K-C3 multitone_build — tones on the IFFT grid, Newman or seeded-random phases, optional notch,
// double-precision render, -12 dBFS average power (peak-limited if PAPR exceeds the headroom).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

int vsg_multitone_build(uint32_t nfft, uint32_t ntones, uint32_t spacing_bins, int newman, uint32_t seed,
			uint32_t notch_center_off, uint32_t notch_tones, int16_t *dst, double *papr_db) {
	if(nfft < 64 || (nfft & (nfft - 1)) || ntones < 1 || spacing_bins < 1) {
		return -1;
	}
	// tones centered on DC: offsets (i - (ntones-1)/2) * spacing, must fit the grid
	if((uint64_t)(ntones - 1) * spacing_bins >= nfft / 2) {
		return -1;
	}
	double *w = calloc((size_t)nfft * 2, sizeof(double));
	if(!w) {
		return -1;
	}
	struct vsg_rng rng;
	vsg_rng_seed(&rng, seed);

	for(uint32_t i = 0; i < ntones; i++) {
		double off2 = ((double)i - (double)(ntones - 1) / 2.0) * (double)spacing_bins * 2.0;	// 2x offset, always integer
		int32_t off = (int32_t)lrint(off2 / 2.0);
		if((int64_t)lrint(off2) & 1) {
			// odd ntones*even spacing edge: (ntones-1)/2 fractional — disallow half-bin placement
			free(w);
			return -1;
		}
		// notch: zero tones within notch_tones/2 of notch_center_off
		if(notch_tones && (uint32_t)labs((long)(off - (int32_t)notch_center_off)) <= notch_tones / 2) {
			continue;
		}
		double ph;
		if(newman) {
			ph = M_PI * (double)i * (double)i / (double)ntones;	// Newman phases
		} else {
			ph = 2.0 * M_PI * (double)vsg_rng_u32(&rng) / 4294967296.0;
		}
		uint32_t bin = (uint32_t)((off + (int32_t)nfft) % (int32_t)nfft);
		w[2 * bin] = cos(ph);
		w[2 * bin + 1] = sin(ph);
	}
	vsg_dfft(w, nfft, 1);

	double p = 0.0;
	double peak = 0.0;
	for(uint32_t i = 0; i < nfft; i++) {
		double m2 = w[2 * i] * w[2 * i] + w[2 * i + 1] * w[2 * i + 1];
		p += m2;
		if(m2 > peak) {
			peak = m2;
		}
	}
	double rms = sqrt(p / (double)nfft);
	peak = sqrt(peak);
	if(rms <= 0.0) {
		free(w);
		return -1;
	}
	if(papr_db) {
		*papr_db = 20.0 * log10(peak / rms);
	}
	// -12 dBFS average power, but never let the peak clip
	double g = 8231.0 / rms;
	if(peak * g > 32767.0) {
		g = 32767.0 / peak;
	}
	for(uint32_t i = 0; i < 2 * nfft; i++) {
		dst[i] = vsg_sat16((int32_t)lrint(w[i] * g));
	}
	free(w);
	return 0;
}
