/* GPU accelerator dispatch facade (Vulkan today; optional direct CUDA later).
 * Always compiled into libpktito so callers can query pk_gpu_describe() on
 * every platform, including macOS or VULKAN=0 builds. */
#include "gpu.h"
#include "pktito.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef PK_VULKAN
#include "vk_internal.h"
#endif

static int env_gpu_mode(void) {
    const char *e = getenv("PKTITO_GPU");
    if (!e || !*e)
        return PK_GPU_MODE_AUTO;
    if (!strcmp(e, "0") || !strcmp(e, "off") || !strcmp(e, "false") || !strcmp(e, "no") || !strcmp(e, "cpu"))
        return PK_GPU_MODE_OFF;
    if (!strcmp(e, "2") || !strcmp(e, "force") || !strcmp(e, "on") || !strcmp(e, "1") || !strcmp(e, "true")
        || !strcmp(e, "yes") || !strcmp(e, "vulkan"))
        return !strcmp(e, "2") || !strcmp(e, "force") ? PK_GPU_MODE_FORCE : PK_GPU_MODE_AUTO;
    return PK_GPU_MODE_AUTO;
}

int pk_gpu_default_mode(void) { return env_gpu_mode(); }

void pk_gpu_probe(pk_gpu_info *out) {
    if (!out)
        return;
    memset(out, 0, sizeof *out);
#ifdef PK_VULKAN
    if (env_gpu_mode() == PK_GPU_MODE_OFF) {
        out->status = PK_GPU_OFF;
        snprintf(out->reason, sizeof out->reason, "disabled by PKTITO_GPU=0");
        return;
    }
    pk_vk_probe(out);
#else
    out->status = PK_GPU_OFF;
    snprintf(out->reason, sizeof out->reason, "built without GPU support");
#endif
}

void pk_gpu_describe(pk_gpu_info *out) { pk_gpu_probe(out); }

void pk_gpu_model_release(const pk_model *m) {
#ifdef PK_VULKAN
    pk_vk_model_release(m);
#else
    (void)m;
#endif
}

pk_gpu_asr *pk_gpu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out)
        memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "disabled (--cpu or PKTITO_GPU=0)");
        }
        return NULL;
    }
#ifdef PK_VULKAN
    return (pk_gpu_asr *)pk_vk_asr_open(m, mode, info_out);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
    return NULL;
#endif
}

void pk_gpu_asr_free(pk_gpu_asr *g) {
#ifdef PK_VULKAN
    pk_vk_asr_free((pk_vk_asr *)g);
#else
    (void)g;
#endif
}

int pk_gpu_asr_info(const pk_gpu_asr *g, pk_gpu_info *out) {
#ifdef PK_VULKAN
    return pk_vk_asr_info((const pk_vk_asr *)g, out);
#else
    (void)g;
    if (out)
        pk_gpu_probe(out);
    return 0;
#endif
}

uint32_t pk_gpu_asr_encode(pk_gpu_asr *g, const float *feat, uint32_t T0, float *x_out) {
#ifdef PK_VULKAN
    return pk_vk_asr_encode((pk_vk_asr *)g, feat, T0, x_out);
#else
    (void)g;
    (void)feat;
    (void)T0;
    (void)x_out;
    return 0;
#endif
}

int pk_gpu_asr_encode_batch(pk_gpu_asr *g, uint32_t B, const float *const *feats,
                            const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
#ifdef PK_VULKAN
    return pk_vk_asr_encode_batch((pk_vk_asr *)g, B, feats, T0s, x_outs, T3_outs);
#else
    (void)g; (void)B; (void)feats; (void)T0s; (void)x_outs; (void)T3_outs;
    return -1;
#endif
}

pk_gpu_diar *pk_gpu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out)
        memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "disabled (--cpu or PKTITO_GPU=0)");
        }
        return NULL;
    }
#ifdef PK_VULKAN
    return (pk_gpu_diar *)pk_vk_diar_open(m, mode, info_out);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
    return NULL;
#endif
}

void pk_gpu_diar_free(pk_gpu_diar *g) {
#ifdef PK_VULKAN
    pk_vk_diar_free((pk_vk_diar *)g);
#else
    (void)g;
#endif
}

int pk_gpu_diar_info(const pk_gpu_diar *g, pk_gpu_info *out) {
#ifdef PK_VULKAN
    return pk_vk_diar_info((const pk_vk_diar *)g, out);
#else
    (void)g;
    if (out)
        pk_gpu_probe(out);
    return 0;
#endif
}

int pk_gpu_diar_step(pk_gpu_diar *g, const float *in, uint32_t T, float *prob_out) {
#ifdef PK_VULKAN
    return pk_vk_diar_step((pk_vk_diar *)g, in, T, prob_out);
#else
    (void)g;
    (void)in;
    (void)T;
    (void)prob_out;
    return -1;
#endif
}
