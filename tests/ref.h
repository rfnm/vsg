// Test-only reference model declarations (see ref.c).
#ifndef VSG_TEST_REF_H
#define VSG_TEST_REF_H

#include "vsg.h"

void ref_nco_gen(struct vsg_nco *st, const int16_t *src, int16_t *dst, uint32_t n, int32_t ddphase, int16_t gain_q15);
void ref_cexp_block(const uint32_t *phase, int16_t *dst, uint32_t n, int16_t gain_q15);
void ref_shape_osc(struct vsg_osc *st, const int16_t *lut, int16_t *dst, uint32_t n);
void ref_env_mul(const int16_t *x, const int16_t *env_q14, int16_t *dst, uint32_t n);
void ref_env_am(const int16_t *x, const int16_t *shape_q15, int16_t offset_q14, int16_t depth_q14, int16_t *dst, uint32_t n);
void ref_pm_exp(struct vsg_pm *st, const int16_t *freq_q15, int16_t *dst, uint32_t n, uint32_t k_dev, int16_t gain_q15);
void ref_firinterp_cc(struct vsg_firinterp *f, const int16_t *syms, uint32_t nsym, int16_t *dst);
void ref_firinterp_rr(struct vsg_firinterp *f, const int16_t *in, uint32_t n, int16_t *dst);
void ref_tx_playback(struct vsg_txpb *st, int16_t *dst, uint32_t n);
void ref_fft_run(struct vsg_fft_plan *p, int16_t *buf, int *block_exp);
void ref_fircc_run(struct vsg_fircc *f, const int16_t *x, uint32_t n, int16_t *dst);
void ref_noise_add(struct vsg_noise *st, const int16_t *x, int16_t *dst, uint32_t n, int16_t gain_q15);
void ref_pnoise_run(struct vsg_pnoise *st, const int16_t *x, int16_t *dst, uint32_t n);
void ref_vscale(const int16_t *x, int16_t *dst, uint32_t n_elems, int16_t gain_q15);
void ref_vconj(const int16_t *x, int16_t *dst, uint32_t n);
void ref_vadd(const int16_t *a, const int16_t *b, int16_t *dst, uint32_t n_elems);
int16_t ref_vmax_abs(const int16_t *x, uint32_t n_elems);
uint64_t ref_vpow_sum(const int16_t *x, uint32_t n);
void ref_f32_to_cs16(const float *x, int16_t *dst, uint32_t n_elems);
void ref_cs16_to_f32(const int16_t *x, float *dst, uint32_t n_elems);

#endif
