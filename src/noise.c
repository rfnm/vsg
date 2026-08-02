// K-C4 gauss_pool_build + K-R8 noise_add.
#if !defined(__aarch64__)
#error "vsg targets aarch64/NEON only"
#endif

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vsg_internal.h"

// Seeded Gaussian pool: Box-Muller pairs in double (config time; statistically equivalent to the
// spec's Ziggurat), band-limited by a brick-wall frequency mask, normalized to -12 dBFS average
// power (RMS magnitude 8231 counts), quantized to cs16.
int vsg_gauss_pool_build(int16_t *pool, uint32_t len, double bw_frac, uint32_t seed) {
	if(len < 1024 || (len & (len - 1)) || bw_frac <= 0.0 || bw_frac > 1.0) {
		return -1;
	}
	double *w = malloc((size_t)len * 2 * sizeof(double));
	if(!w) {
		return -1;
	}
	struct vsg_rng rng;
	vsg_rng_seed(&rng, seed);
	for(uint32_t i = 0; i < len; i++) {
		// Box-Muller; u1 in (0,1], u2 in [0,1)
		double u1 = ((double)vsg_rng_u32(&rng) + 1.0) / 4294967296.0;
		double u2 = (double)vsg_rng_u32(&rng) / 4294967296.0;
		double m = sqrt(-2.0 * log(u1));
		w[2 * i] = m * cos(2.0 * M_PI * u2);
		w[2 * i + 1] = m * sin(2.0 * M_PI * u2);
	}
	if(bw_frac < 1.0) {
		vsg_dfft(w, len, 0);
		uint32_t keep = (uint32_t)((double)len * bw_frac / 2.0);	// bins each side of DC
		for(uint32_t i = keep + 1; i < len - keep; i++) {
			w[2 * i] = 0.0;
			w[2 * i + 1] = 0.0;
		}
		vsg_dfft(w, len, 1);
	}
	double p = 0.0;
	for(uint32_t i = 0; i < len; i++) {
		p += w[2 * i] * w[2 * i] + w[2 * i + 1] * w[2 * i + 1];
	}
	double g = 8231.0 / sqrt(p / (double)len);	// -12 dBFS average power
	for(uint32_t i = 0; i < 2 * len; i++) {
		pool[i] = vsg_sat16((int32_t)lrint(w[i] * g));
	}
	free(w);
	return 0;
}

void vsg_noise_init(struct vsg_noise *st, const int16_t *pool, uint32_t len, uint32_t seed) {
	st->pool = pool;
	st->len = len;
	st->pos = 0;
	vsg_rng_seed(&st->rng, seed);
}

void vsg_noise_add(struct vsg_noise *st, const int16_t *x, int16_t *dst, uint32_t n, int16_t gain_q15) {
	// re-draw the read offset each block so the pool cycle doesn't tone up
	uint32_t mask = st->len - 1;
	uint32_t pos = vsg_rng_u32(&st->rng) & mask;
	uint32_t done = 0;

	while(done < n) {
		uint32_t chunk = st->len - pos;
		if(chunk > n - done) {
			chunk = n - done;
		}
		const int16_t *np = st->pool + (size_t)pos * 2;
		int16_t *dp = dst + (size_t)done * 2;
		uint32_t c4 = chunk & ~3u;
		int16x8_t g = vdupq_n_s16(gain_q15);
		if(x) {
			const int16_t *xp = x + (size_t)done * 2;
			for(uint32_t i = 0; i < c4; i += 4) {
				int16x8_t nv = vqrdmulhq_s16(vld1q_s16(np + 2 * i), g);
				vst1q_s16(dp + 2 * i, vqaddq_s16(vld1q_s16(xp + 2 * i), nv));
			}
			for(uint32_t i = c4; i < chunk; i++) {
				dp[2 * i] = vsg_sat16((int32_t)xp[2 * i] + vsg_q15mul(np[2 * i], gain_q15));
				dp[2 * i + 1] = vsg_sat16((int32_t)xp[2 * i + 1] + vsg_q15mul(np[2 * i + 1], gain_q15));
			}
		} else {
			for(uint32_t i = 0; i < c4; i += 4) {
				vst1q_s16(dp + 2 * i, vqrdmulhq_s16(vld1q_s16(np + 2 * i), g));
			}
			for(uint32_t i = c4; i < chunk; i++) {
				dp[2 * i] = vsg_q15mul(np[2 * i], gain_q15);
				dp[2 * i + 1] = vsg_q15mul(np[2 * i + 1], gain_q15);
			}
		}
		pos = (pos + chunk) & mask;
		done += chunk;
	}
	st->pos = pos;
}
