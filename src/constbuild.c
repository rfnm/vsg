// K-C2 const_build — constellation table builders (float internally, config time).
// Label conventions are documented in vsg.h; anything nonstandard goes through _custom.
#include <math.h>
#include <string.h>
#include "vsg_internal.h"

// Quantize float points (any scale) into the table: normalize peak magnitude to peak_q15,
// compute rms_q15, round to int16.
static int vsg_const_finish(struct vsg_modtable *t, const double *iq, int16_t peak_q15) {
	uint32_t np = t->npoints;
	double peak = 0.0;
	for(uint32_t k = 0; k < np; k++) {
		double m = hypot(iq[2 * k], iq[2 * k + 1]);
		if(m > peak) {
			peak = m;
		}
	}
	if(peak <= 0.0 || peak_q15 <= 0) {
		return -1;
	}
	double g = (double)peak_q15 / peak;
	double psum = 0.0;
	for(uint32_t k = 0; k < np; k++) {
		double vi = iq[2 * k] * g;
		double vq = iq[2 * k + 1] * g;
		t->iq[2 * k] = vsg_sat16((int32_t)lrint(vi));
		t->iq[2 * k + 1] = vsg_sat16((int32_t)lrint(vq));
		psum += vi * vi + vq * vq;
	}
	t->rms_q15 = (int16_t)lrint(sqrt(psum / (double)np));
	return 0;
}

// n-bit binary-reflected gray code inverse: position p such that gray(p) == label
static uint32_t vsg_gray_inv(uint32_t label) {
	uint32_t p = label;
	for(uint32_t sh = 1; sh < 32; sh <<= 1) {
		p ^= p >> sh;
	}
	return p;
}

int vsg_const_build(struct vsg_modtable *t, enum vsg_const_family fam, uint32_t bps, int16_t peak_q15) {
	if(bps < 1 || bps > 8) {
		return -1;
	}
	memset(t, 0, sizeof(*t));
	t->bps = bps;
	t->npoints = 1u << bps;
	uint32_t np = t->npoints;
	double iq[512];

	switch(fam) {
	case VSG_CONST_PSK: {
		// gray-coded positions; phase offset pi/4 for QPSK, 0 otherwise
		double off = (np == 4) ? (M_PI / 4.0) : 0.0;
		for(uint32_t label = 0; label < np; label++) {
			uint32_t pos = vsg_gray_inv(label) & (np - 1);
			double a = 2.0 * M_PI * (double)pos / (double)np + off;
			iq[2 * label] = cos(a);
			iq[2 * label + 1] = sin(a);
		}
		break;
	}
	case VSG_CONST_QAM: {
		if(bps % 2 == 0) {
			// square, per-axis gray: label = [q bits | i bits], LSBs on I
			uint32_t side = 1u << (bps / 2);
			for(uint32_t label = 0; label < np; label++) {
				uint32_t li = label & (side - 1);
				uint32_t lq = label >> (bps / 2);
				double vi = 2.0 * (double)vsg_gray_inv(li) - (double)(side - 1);
				double vq = 2.0 * (double)vsg_gray_inv(lq) - (double)(side - 1);
				iq[2 * label] = vi;
				iq[2 * label + 1] = vq;
			}
		} else if(bps == 3) {
			// 2x4 rectangle, per-axis gray
			for(uint32_t label = 0; label < 8; label++) {
				uint32_t li = label & 3;
				uint32_t lq = label >> 2;
				iq[2 * label] = 2.0 * (double)vsg_gray_inv(li) - 3.0;
				iq[2 * label + 1] = 2.0 * (double)lq - 1.0;
			}
		} else {
			// cross (32/128): full square minus corner blocks, row-scan labels (documented non-gray)
			uint32_t side = (bps == 5) ? 6 : 12;
			uint32_t corner = (bps == 5) ? 1 : 2;
			uint32_t label = 0;
			for(uint32_t r = 0; r < side; r++) {
				for(uint32_t c = 0; c < side; c++) {
					int in_corner = (r < corner || r >= side - corner) && (c < corner || c >= side - corner);
					if(in_corner) {
						continue;
					}
					iq[2 * label] = 2.0 * (double)c - (double)(side - 1);
					iq[2 * label + 1] = 2.0 * (double)r - (double)(side - 1);
					label++;
				}
			}
			if(label != np) {
				return -1;
			}
		}
		break;
	}
	case VSG_CONST_ASK: {
		// unipolar equally spaced amplitudes 0..1 on I, natural label order
		for(uint32_t label = 0; label < np; label++) {
			iq[2 * label] = (double)label / (double)(np - 1);
			iq[2 * label + 1] = 0.0;
		}
		break;
	}
	default:
		return -1;
	}
	return vsg_const_finish(t, iq, peak_q15);
}

int vsg_const_build_apsk(struct vsg_modtable *t, uint32_t nrings, const uint32_t *counts, const double *radii, const double *phase_deg, int16_t peak_q15) {
	uint32_t np = 0;
	for(uint32_t r = 0; r < nrings; r++) {
		np += counts[r];
	}
	// APSK sizes are powers of two in practice (16/32-APSK); require it so the mapper mask works
	if(np < 2 || np > 256 || (np & (np - 1))) {
		return -1;
	}
	memset(t, 0, sizeof(*t));
	t->npoints = np;
	uint32_t bps = 0;
	while((1u << bps) < np) {
		bps++;
	}
	t->bps = bps;

	double iq[512];
	uint32_t label = 0;
	for(uint32_t r = 0; r < nrings; r++) {
		for(uint32_t k = 0; k < counts[r]; k++) {
			double a = 2.0 * M_PI * (double)k / (double)counts[r] + phase_deg[r] * M_PI / 180.0;
			iq[2 * label] = radii[r] * cos(a);
			iq[2 * label + 1] = radii[r] * sin(a);
			label++;
		}
	}
	return vsg_const_finish(t, iq, peak_q15);
}

int vsg_const_build_custom(struct vsg_modtable *t, uint32_t bps, const float *iq_in, int16_t peak_q15) {
	if(bps < 1 || bps > 8) {
		return -1;
	}
	memset(t, 0, sizeof(*t));
	t->bps = bps;
	t->npoints = 1u << bps;
	double iq[512];
	for(uint32_t k = 0; k < 2 * t->npoints; k++) {
		iq[k] = (double)iq_in[k];
	}
	return vsg_const_finish(t, iq, peak_q15);
}
