// K-C7 sweep_sched — pure control plane.
#include <math.h>
#include "vsg_internal.h"

// Step sweep: linear interpolation of {freq, level, dwell} anchors onto nout evenly spaced steps.
void vsg_sweep_interp(const struct vsg_sweep_pt *pts, uint32_t npts, struct vsg_sweep_pt *out, uint32_t nout) {
	for(uint32_t i = 0; i < nout; i++) {
		double t = (nout > 1) ? (double)i * (double)(npts - 1) / (double)(nout - 1) : 0.0;
		uint32_t k = (uint32_t)t;
		if(k >= npts - 1) {
			k = npts - 2;
		}
		double f = t - (double)k;
		if(npts == 1) {
			out[i] = pts[0];
			continue;
		}
		out[i].freq_hz = pts[k].freq_hz + f * (pts[k + 1].freq_hz - pts[k].freq_hz);
		out[i].level_db = pts[k].level_db + f * (pts[k + 1].level_db - pts[k].level_db);
		out[i].dwell_us = pts[k].dwell_us + f * (pts[k + 1].dwell_us - pts[k].dwell_us);
	}
}

// Ramp sweep: K-R1 chirp parameters. Sweep starts at -span/2, ends at +span/2 after sweep_s
// seconds; caller re-arms (or reloads dphase0) per sweep period for the sawtooth.
void vsg_ramp_sweep_calc(double span_hz, double sweep_s, double fs, uint32_t *dphase0, int32_t *ddphase) {
	double nsamp = sweep_s * fs;
	*dphase0 = (uint32_t)(int64_t)llrint(-span_hz / 2.0 / fs * 4294967296.0);
	*ddphase = (int32_t)llrint(span_hz / fs * 4294967296.0 / nsamp);
}
