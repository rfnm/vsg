// K-C5 lut_build — shared complex-exponential LUT and shape-oscillator LUTs (config time, float ok).
#include <math.h>
#include "vsg_internal.h"

int16_t vsg_cexp_lut[4096];

void vsg_init(void) {
	static int done;
	if(!done) {
		vsg_cexp_lut_build();
		done = 1;
	}
}

void vsg_cexp_lut_build(void) {
	int16_t vi[1024];
	int16_t vq[1024];
	for(uint32_t k = 0; k < 1024; k++) {
		double a = 2.0 * M_PI * (double)k / 1024.0;
		vi[k] = (int16_t)lrint(32767.0 * cos(a));
		vq[k] = (int16_t)lrint(32767.0 * sin(a));
	}
	for(uint32_t k = 0; k < 1024; k++) {
		uint32_t kn = (k + 1) & 1023;
		vsg_cexp_lut[4 * k] = vi[k];
		vsg_cexp_lut[4 * k + 1] = vq[k];
		vsg_cexp_lut[4 * k + 2] = (int16_t)(vi[kn] - vi[k]);
		vsg_cexp_lut[4 * k + 3] = (int16_t)(vq[kn] - vq[k]);
	}
}

// Shape LUTs are 1024 (value, delta) pairs. Square gets raised-cosine edges (spec K-R2: a few-sample
// edge to bound spectrum); with 1024 points per cycle at Hz..kHz rates an 8-sample half-edge is
// still a tiny fraction of the period.
#define VSG_SQUARE_EDGE 8

void vsg_shape_lut_build(enum vsg_shape shape, int16_t *lut) {
	int16_t v[1024];
	for(uint32_t k = 0; k < 1024; k++) {
		double y = 0.0;
		double t = (double)k / 1024.0;
		switch(shape) {
		case VSG_SHAPE_SINE:
			y = sin(2.0 * M_PI * t);
			break;
		case VSG_SHAPE_TRIANGLE:
			// starts at 0, peaks +1 at t=0.25, -1 at t=0.75 (matches sine phasing)
			y = (t < 0.25) ? (4.0 * t) : (t < 0.75) ? (2.0 - 4.0 * t) : (4.0 * t - 4.0);
			break;
		case VSG_SHAPE_SQUARE: {
			// +1 first half, -1 second half, raised-cosine transitions centered at 0 and 0.5
			double e = (double)VSG_SQUARE_EDGE;
			double kk = (double)k;
			if(kk < e) {
				y = -cos(M_PI * (kk + e) / (2.0 * e));			// rising edge centered at k=0
			} else if(kk >= 512.0 - e && kk < 512.0 + e) {
				y = cos(M_PI * (kk - (512.0 - e)) / (2.0 * e));		// falling edge centered at k=512
			} else if(kk >= 1024.0 - e) {
				y = -cos(M_PI * ((kk - 1024.0) + e) / (2.0 * e));	// wrap of the rising edge
			} else {
				y = (kk < 512.0) ? 1.0 : -1.0;
			}
			break;
		}
		case VSG_SHAPE_RAMP:
			// -1 .. +1 sawtooth over one cycle
			y = 2.0 * t - 1.0;
			break;
		}
		v[k] = (int16_t)lrint(32767.0 * y);
	}
	for(uint32_t k = 0; k < 1024; k++) {
		uint32_t kn = (k + 1) & 1023;
		int32_t d = (int32_t)v[kn] - v[k];
		// ramp wrap delta (-2 full scale) doesn't fit int16; clamp — the wrap segment is the
		// discontinuity anyway, interp there is meaningless
		lut[2 * k] = v[k];
		lut[2 * k + 1] = vsg_sat16(d);
	}
}
