/* Nemotron-3 Diarization Vulkan encoder (Phase 1 stub — wired in Phase 4). */
#include "vk_internal.h"

#include <stdlib.h>

struct pk_vk_diar {
    pk_vk_ctx  *vk;
    pk_gpu_info info;
};

pk_vk_diar *pk_vk_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    (void)m;
    pk_gpu_info info;
    pk_vk_ctx *vk = pk_vk_acquire(mode, &info);
    if (info_out) *info_out = info;
    if (!vk) return NULL;
    pk_vk_diar *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    g->vk = vk;
    g->info = info;
    return g;
}

void pk_vk_diar_free(pk_vk_diar *g) { free(g); }

int pk_vk_diar_info(const pk_vk_diar *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_vk_probe(out);
        return 0;
    }
    if (out) *out = g->info;
    return 0; /* Becomes 1 once Phase 4 diarization execution is active */
}

void pk_vk_diar_release(const pk_model *m) {
    (void)m;
}

int pk_vk_diar_step(pk_vk_diar *g, const float *in, uint32_t T, float *prob_out) {
    (void)g; (void)in; (void)T; (void)prob_out;
    return -1; /* Phase 4 replaces this with full 31-layer GPU execution */
}
