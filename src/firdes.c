// K-C1 firdes — pulse-shaping prototype design + Q15 polyphase quantization for K-R5.
// Float/double internally; runs once per settings change.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

static double vsg_rrc_tap(double t, double a) {
	// t in symbols. Standard RRC impulse response (relative shape; DC gain normalized by caller).
	if(fabs(t) < 1e-9) {
		return 1.0 - a + 4.0 * a / M_PI;
	}
	if(a > 0.0 && fabs(fabs(t) - 1.0 / (4.0 * a)) < 1e-9) {
		return (a / sqrt(2.0)) * ((1.0 + 2.0 / M_PI) * sin(M_PI / (4.0 * a)) + (1.0 - 2.0 / M_PI) * cos(M_PI / (4.0 * a)));
	}
	return (sin(M_PI * t * (1.0 - a)) + 4.0 * a * t * cos(M_PI * t * (1.0 + a))) / (M_PI * t * (1.0 - 16.0 * a * a * t * t));
}

int vsg_firdes(enum vsg_pulse type, uint32_t L, uint32_t span, double param, float *taps) {
	if(L < 1 || L > 16 || span < 1 || span > 64) {
		return -1;
	}
	uint32_t n = L * span;
	double c = (double)(n - 1) / 2.0;
	double sum = 0.0;
	double tmp[16 * 64];

	for(uint32_t k = 0; k < n; k++) {
		double t = ((double)k - c) / (double)L;	// time in symbols, centered
		double y = 0.0;
		switch(type) {
		case VSG_PULSE_RRC:
			if(param <= 0.0 || param > 1.0) {
				return -1;
			}
			y = vsg_rrc_tap(t, param);
			break;
		case VSG_PULSE_GAUSSIAN: {
			if(param <= 0.0) {
				return -1;
			}
			// GMSK-style Gaussian, sigma in symbols from BT
			double sigma = sqrt(log(2.0)) / (2.0 * M_PI * param);
			y = exp(-t * t / (2.0 * sigma * sigma));
			break;
		}
		case VSG_PULSE_RECT:
			y = (fabs(t) < 0.5 || (fabs(fabs(t) - 0.5) < 1e-9 && t < 0.0)) ? 1.0 : 0.0;
			break;
		case VSG_PULSE_HALFSINE:
			// half sine over the full span; span = 2 gives the MSK/OQPSK pulse
			y = sin(M_PI * ((double)k + 0.5) / (double)n);
			break;
		default:
			return -1;
		}
		tmp[k] = y;
		sum += y;
	}
	if(sum <= 0.0) {
		return -1;
	}
	// normalize DC gain to L: each polyphase bank then has ~unity gain, preserving symbol amplitude
	double g = (double)L / sum;
	for(uint32_t k = 0; k < n; k++) {
		taps[k] = (float)(tmp[k] * g);
	}
	return 0;
}

// Quantize float prototype into the runtime layout: per-bank taps, reversed for forward-walking
// convolution, zero-padded to a multiple of 4 taps per bank, complex path additionally duplicated
// per I/Q lane. Common output shift maximizing precision under the overflow guards documented in vsg.h.
int vsg_firinterp_init(struct vsg_firinterp *f, const float *taps, uint32_t L, uint32_t span, uint32_t oq_stagger, uint32_t max_nsym) {
	if(L < 1 || L > 16 || span < 1 || span > 64 || max_nsym == 0) {
		return -1;
	}
	if(oq_stagger && (L & 1)) {
		return -1;
	}
	memset(f, 0, sizeof(*f));
	f->L = L;
	f->span = span;
	f->ntaps_pp = (span + 3) & ~3u;
	f->max_nsym = max_nsym;
	f->oq_stagger = oq_stagger;

	uint32_t tp = f->ntaps_pp;

	double maxtap = 0.0;
	for(uint32_t k = 0; k < L * span; k++) {
		if(fabs((double)taps[k]) > maxtap) {
			maxtap = fabs((double)taps[k]);
		}
	}
	if(maxtap <= 0.0) {
		return -1;
	}

	// pick the largest shift such that max|tap_q| <= 32767 and per-bank sum|tap_q| <= 65535
	int sh;
	for(sh = 20; sh > 4; sh--) {
		if(lrint(maxtap * (double)(1 << sh)) > 32767) {
			continue;
		}
		int ok = 1;
		for(uint32_t p = 0; p < L && ok; p++) {
			long ssum = 0;
			for(uint32_t j = 0; j < span; j++) {
				ssum += labs(lrint((double)taps[j * L + p] * (double)(1 << sh)));
			}
			if(ssum > 65535) {
				ok = 0;
			}
		}
		if(ok) {
			break;
		}
	}
	if(sh <= 4) {
		return -1;
	}
	f->shift = sh;

	f->taps = aligned_alloc(16, (size_t)L * tp * 2 * sizeof(int16_t));
	f->taps_r = aligned_alloc(16, (size_t)L * tp * sizeof(int16_t));
	f->hist = calloc((size_t)(tp - 1) * 2, sizeof(int16_t));
	f->work = aligned_alloc(16, (size_t)(tp - 1 + max_nsym) * 2 * sizeof(int16_t));
	f->oq_dline = calloc((L / 2) ? (L / 2) : 1, sizeof(int16_t));
	if(!f->taps || !f->taps_r || !f->hist || !f->work || !f->oq_dline) {
		vsg_firinterp_free(f);
		return -1;
	}

	// bank p, tap j (j = 0..span-1) is proto[j*L + p]; reversed with zero padding at the low
	// (oldest-reach) end: tr[k] = t[tp-1-k] for tp-1-k < span, else 0
	for(uint32_t p = 0; p < L; p++) {
		for(uint32_t k = 0; k < tp; k++) {
			uint32_t j = tp - 1 - k;
			int16_t q = 0;
			if(j < span) {
				q = (int16_t)lrint((double)taps[j * L + p] * (double)(1 << sh));
			}
			f->taps_r[p * tp + k] = q;
			f->taps[(p * tp + k) * 2] = q;
			f->taps[(p * tp + k) * 2 + 1] = q;
		}
	}
	return 0;
}

void vsg_firinterp_reset(struct vsg_firinterp *f) {
	memset(f->hist, 0, (size_t)(f->ntaps_pp - 1) * 2 * sizeof(int16_t));
	if(f->oq_dline && f->L / 2) {
		memset(f->oq_dline, 0, (size_t)(f->L / 2) * sizeof(int16_t));
	}
	f->oq_pos = 0;
}

void vsg_firinterp_free(struct vsg_firinterp *f) {
	free(f->taps);
	free(f->taps_r);
	free(f->hist);
	free(f->work);
	free(f->oq_dline);
	memset(f, 0, sizeof(*f));
}
