/* Internal GPU accelerator facade for core/ (Vulkan today, optional direct
 * CUDA in the future). core/ includes only this header and never depends on
 * a specific GPU API. When built without any GPU backend (e.g. macOS or
 * VULKAN=0), core/ still compiles cleanly against the stub implementations
 * or #ifdef PK_GPU guards. */
#ifndef PK_GPU_H
#define PK_GPU_H

#include "pktito.h"

#include <stddef.h>
#include <stdint.h>

typedef struct pk_gpu_asr  pk_gpu_asr;
typedef struct pk_gpu_diar pk_gpu_diar;

/* Machine-level probe (lazy, cached once per process). */
void pk_gpu_probe(pk_gpu_info *out);

/* GPU mode constants matching pk_asr_set_gpu / pk_diar_set_gpu:
 *   0 = off (force CPU), 1 = auto (default), 2 = force GPU if any exists. */
enum {
    PK_GPU_MODE_OFF   = 0,
    PK_GPU_MODE_AUTO  = 1,
    PK_GPU_MODE_FORCE = 2
};

/* Default mode from PKTITO_GPU env var:
 *   0|off|false|no|cpu -> PK_GPU_MODE_OFF
 *   unset|auto         -> PK_GPU_MODE_AUTO
 *   1|2|on|true|yes|force|vulkan -> PK_GPU_MODE_FORCE
 * (In the C API pk_asr_set_gpu / pk_diar_set_gpu, 0=off, 1=auto, 2=force.) */
int pk_gpu_default_mode(void);

/* Drop any cached GPU weights owned by model m (called from pk_model_free). */
void pk_gpu_model_release(const pk_model *m);

/* Parakeet Conformer encoder on GPU (subsampling + all Conformer layers). */
#define PK_GPU_ASR_MAX_BATCH 4

pk_gpu_asr *pk_gpu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_gpu_asr_free(pk_gpu_asr *g);
int         pk_gpu_asr_info(const pk_gpu_asr *g, pk_gpu_info *out);
/* feat[T0][n_mels] -> x_out[T3][d_model]. Returns T3 on success, 0 on
 * fallback (caller runs CPU encoder). */
uint32_t    pk_gpu_asr_encode(pk_gpu_asr *g, const float *feat, uint32_t T0, float *x_out);
/* Batched Conformer encoder over B (1..4) chunks in one GPU submit.
 * Returns 0 on success (filling T3_outs[0..B-1]), -1 on fallback. */
int         pk_gpu_asr_encode_batch(pk_gpu_asr *g, uint32_t B, const float *const *feats,
                                    const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs);

/* Nemotron-3 Diarization 31-layer RoPE Transformer + upsampler + head on GPU. */
pk_gpu_diar *pk_gpu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void         pk_gpu_diar_free(pk_gpu_diar *g);
int          pk_gpu_diar_info(const pk_gpu_diar *g, pk_gpu_info *out);
/* in[T][D] (stacked cache + FIFO + chunk) -> prob_out[U*T][S].
 * Returns 0 on success, -1 on fallback (caller runs CPU diarizer). */
int          pk_gpu_diar_step(pk_gpu_diar *g, const float *in, uint32_t T, float *prob_out);

#endif /* PK_GPU_H */
