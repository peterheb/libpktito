/* Parakeet FastConformer Vulkan encoder (Phase 1 stub — wired in Phase 3). */
#include "vk_internal.h"

#include <stdlib.h>

struct pk_vk_asr {
    pk_vk_ctx  *vk;
    pk_gpu_info info;
};

pk_vk_asr *pk_vk_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    (void)m;
    pk_gpu_info info;
    pk_vk_ctx *vk = pk_vk_acquire(mode, &info);
    if (info_out) *info_out = info;
    if (!vk) return NULL;
    pk_vk_asr *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    g->vk = vk;
    g->info = info;
    return g;
}

void pk_vk_asr_free(pk_vk_asr *g) { free(g); }

int pk_vk_asr_info(const pk_vk_asr *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_vk_probe(out);
        return 0;
    }
    if (out) *out = g->info;
    return 0; /* Becomes 1 once Phase 3 encoder execution is active */
}

uint32_t pk_vk_asr_encode(pk_vk_asr *g, const float *s5, const float *pe, uint32_t T3,
                          float *x_out, float *jenc_out) {
    (void)g; (void)s5; (void)pe; (void)T3; (void)x_out; (void)jenc_out;
    return 0; /* Phase 3 replaces this with full 24-layer GPU execution */
}
