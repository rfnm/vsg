// Internal double-precision radix-2 FFT for config-time builders (K-C3 multitone, K-C4 AWGN pool).
// In-place, interleaved double re/im, any power of two. Not speed-critical.
#include <math.h>
#include "vsg_internal.h"

void vsg_dfft(double *x, uint32_t n, int inverse) {
	// bit-reversal permutation
	for(uint32_t i = 1, j = 0; i < n; i++) {
		uint32_t bit = n >> 1;
		for(; j & bit; bit >>= 1) {
			j ^= bit;
		}
		j |= bit;
		if(i < j) {
			double tr = x[2 * i];
			double ti = x[2 * i + 1];
			x[2 * i] = x[2 * j];
			x[2 * i + 1] = x[2 * j + 1];
			x[2 * j] = tr;
			x[2 * j + 1] = ti;
		}
	}
	for(uint32_t len = 2; len <= n; len <<= 1) {
		double ang = 2.0 * M_PI / (double)len * (inverse ? 1.0 : -1.0);
		double wr = cos(ang);
		double wi = sin(ang);
		for(uint32_t i = 0; i < n; i += len) {
			double cr = 1.0;
			double ci = 0.0;
			for(uint32_t j = 0; j < len / 2; j++) {
				uint32_t a = i + j;
				uint32_t b = i + j + len / 2;
				double ur = x[2 * a];
				double ui = x[2 * a + 1];
				double vr = x[2 * b] * cr - x[2 * b + 1] * ci;
				double vi = x[2 * b] * ci + x[2 * b + 1] * cr;
				x[2 * a] = ur + vr;
				x[2 * a + 1] = ui + vi;
				x[2 * b] = ur - vr;
				x[2 * b + 1] = ui - vi;
				double ncr = cr * wr - ci * wi;
				ci = cr * wi + ci * wr;
				cr = ncr;
			}
		}
	}
	if(inverse) {
		for(uint32_t i = 0; i < 2 * n; i++) {
			x[i] /= (double)n;
		}
	}
}
