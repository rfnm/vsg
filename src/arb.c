// K-C6 arb_load — file ingest into DDR-resident cs16 buffers (malloc'd; waveforms never touch
// eMMC — read-only source files can live anywhere). CSV, raw bin (cs16/cf32), 2-channel WAV
// (PCM16 / float32). Midas Blue (.tmp/.prm) and .seq containers: not implemented yet.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "vsg_internal.h"

static int vsg_arb_autoscale(float *iq, uint32_t n, int16_t peak_q15, int16_t **out, uint32_t *n_out) {
	float peak = 0.0f;
	for(uint32_t i = 0; i < 2 * n; i++) {
		float a = fabsf(iq[i]);
		if(a > peak) {
			peak = a;
		}
	}
	int16_t *q = malloc((size_t)n * 4);
	if(!q) {
		return -1;
	}
	float g = (peak_q15 > 0 && peak > 0.0f) ? (float)peak_q15 / peak : 1.0f;
	for(uint32_t i = 0; i < 2 * n; i++) {
		q[i] = vsg_sat16((int32_t)lrintf(iq[i] * g));
	}
	*out = q;
	*n_out = n;
	return 0;
}

int vsg_arb_load_csv(const char *path, int16_t peak_q15, int16_t **out, uint32_t *n_out) {
	FILE *fp = fopen(path, "r");
	if(!fp) {
		return -1;
	}
	uint32_t cap = 65536;
	uint32_t n = 0;
	float *iq = malloc((size_t)cap * 2 * sizeof(float));
	char line[256];
	while(iq && fgets(line, sizeof(line), fp)) {
		float i, q;
		if(sscanf(line, " %f , %f", &i, &q) != 2 && sscanf(line, " %f %f", &i, &q) != 2) {
			continue;	// skip headers/blank lines
		}
		if(n == cap) {
			cap *= 2;
			float *ni = realloc(iq, (size_t)cap * 2 * sizeof(float));
			if(!ni) {
				free(iq);
				iq = NULL;
				break;
			}
			iq = ni;
		}
		iq[2 * n] = i;
		iq[2 * n + 1] = q;
		n++;
	}
	fclose(fp);
	if(!iq || n == 0) {
		free(iq);
		return -1;
	}
	int ret = vsg_arb_autoscale(iq, n, peak_q15, out, n_out);
	free(iq);
	return ret;
}

int vsg_arb_load_bin(const char *path, int is_f32, int16_t peak_q15, int16_t **out, uint32_t *n_out) {
	FILE *fp = fopen(path, "rb");
	if(!fp) {
		return -1;
	}
	fseek(fp, 0, SEEK_END);
	long sz = ftell(fp);
	fseek(fp, 0, SEEK_SET);
	uint32_t esz = is_f32 ? 8 : 4;
	uint32_t n = (uint32_t)((unsigned long)sz / esz);
	if(n == 0) {
		fclose(fp);
		return -1;
	}
	int ret = -1;
	if(is_f32) {
		float *iq = malloc((size_t)n * 2 * sizeof(float));
		if(iq && fread(iq, 8, n, fp) == n) {
			ret = vsg_arb_autoscale(iq, n, peak_q15, out, n_out);
		}
		free(iq);
	} else {
		int16_t *q = malloc((size_t)n * 4);
		if(q && fread(q, 4, n, fp) == n) {
			if(peak_q15 > 0) {
				int16_t peak = vsg_vmax_abs(q, 2 * n);
				if(peak > 0) {
					// scale up/down to peak_q15 via Q15 gain (down) or leave as-is when close
					if(peak > peak_q15) {
						int16_t g = (int16_t)(((int32_t)peak_q15 << 15) / peak);
						vsg_vscale(q, q, 2 * n, g);
					}
				}
			}
			*out = q;
			*n_out = n;
			ret = 0;
			q = NULL;
		}
		free(q);
	}
	fclose(fp);
	return ret;
}

// minimal RIFF/WAVE reader: 2-channel PCM16 or IEEE float32
int vsg_arb_load_wav(const char *path, int16_t **out, uint32_t *n_out, uint32_t *rate_out) {
	FILE *fp = fopen(path, "rb");
	if(!fp) {
		return -1;
	}
	uint8_t hdr[12];
	if(fread(hdr, 1, 12, fp) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
		fclose(fp);
		return -1;
	}
	uint16_t fmt = 0;
	uint16_t nch = 0;
	uint16_t bits = 0;
	uint32_t rate = 0;
	int ret = -1;
	for(;;) {
		uint8_t ch[8];
		if(fread(ch, 1, 8, fp) != 8) {
			break;
		}
		uint32_t clen = (uint32_t)ch[4] | ((uint32_t)ch[5] << 8) | ((uint32_t)ch[6] << 16) | ((uint32_t)ch[7] << 24);
		if(!memcmp(ch, "fmt ", 4)) {
			uint8_t f[16];
			if(clen < 16 || fread(f, 1, 16, fp) != 16) {
				break;
			}
			fmt = (uint16_t)(f[0] | (f[1] << 8));
			nch = (uint16_t)(f[2] | (f[3] << 8));
			rate = (uint32_t)f[4] | ((uint32_t)f[5] << 8) | ((uint32_t)f[6] << 16) | ((uint32_t)f[7] << 24);
			bits = (uint16_t)(f[14] | (f[15] << 8));
			if(clen > 16) {
				fseek(fp, (long)(clen - 16 + (clen & 1)), SEEK_CUR);
			}
		} else if(!memcmp(ch, "data", 4)) {
			if(nch != 2) {
				break;
			}
			if(fmt == 1 && bits == 16) {
				uint32_t n = clen / 4;
				int16_t *q = malloc((size_t)n * 4);
				if(q && fread(q, 4, n, fp) == n) {
					*out = q;
					*n_out = n;
					if(rate_out) {
						*rate_out = rate;
					}
					ret = 0;
					q = NULL;
				}
				free(q);
			} else if(fmt == 3 && bits == 32) {
				uint32_t n = clen / 8;
				float *iq = malloc((size_t)n * 2 * sizeof(float));
				if(iq && fread(iq, 8, n, fp) == n) {
					int16_t *q = malloc((size_t)n * 4);
					if(q) {
						vsg_f32_to_cs16(iq, q, 2 * n);
						*out = q;
						*n_out = n;
						if(rate_out) {
							*rate_out = rate;
						}
						ret = 0;
					}
				}
				free(iq);
			}
			break;
		} else {
			fseek(fp, (long)(clen + (clen & 1)), SEEK_CUR);
		}
	}
	fclose(fp);
	return ret;
}
