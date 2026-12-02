/* Internal Vulkan context, buffer, pipeline, and model weight declarations. */
#ifndef PK_VK_INTERNAL_H
#define PK_VK_INTERNAL_H

#include "gpu.h"
#include "pool.h"
#include "vk_min.h"

#include <stddef.h>
#include <stdint.h>

enum {
    PK_VK_TIER_NONE        = 0,
    PK_VK_TIER_1_W8A16     = 1, /* VK_KHR_cooperative_matrix f16x16x16 -> f32 */
    PK_VK_TIER_2_Q8_DOT4X8 = 2, /* dotPacked4x8EXT, native PK_Q8, exact qb=32 */
    PK_VK_TIER_3_W8A16     = 3  /* f16vec2 fallback (Vega 8, Vulkan 1.2) */
};

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   size;
    void          *mapped;     /* non-NULL if host-visible & permanently mapped */
    int            coherent;   /* 1 if HOST_COHERENT */
    int            device_only;/* 1 if pure DEVICE_LOCAL (requires staging copy) */
} pk_vk_buf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
    uint32_t              n_bindings;
    uint32_t              pc_size;
} pk_vk_pipe;

typedef struct {
    void *lib;
    PFN_vkGetInstanceProcAddr                             vkGetInstanceProcAddr;
    PFN_vkCreateInstance                                  vkCreateInstance;
    PFN_vkDestroyInstance                                 vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices                        vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties                     vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2                    vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2                      vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties          vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties               vkGetPhysicalDeviceMemoryProperties;
    PFN_vkEnumerateDeviceExtensionProperties              vkEnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkCreateDevice                                    vkCreateDevice;
    PFN_vkDestroyDevice                                   vkDestroyDevice;
    PFN_vkGetDeviceProcAddr                               vkGetDeviceProcAddr;

    PFN_vkGetDeviceQueue             vkGetDeviceQueue;
    PFN_vkQueueSubmit                vkQueueSubmit;
    PFN_vkQueueWaitIdle              vkQueueWaitIdle;
    PFN_vkDeviceWaitIdle             vkDeviceWaitIdle;
    PFN_vkCreateFence                vkCreateFence;
    PFN_vkDestroyFence               vkDestroyFence;
    PFN_vkResetFences                vkResetFences;
    PFN_vkWaitForFences              vkWaitForFences;
    PFN_vkCreateBuffer               vkCreateBuffer;
    PFN_vkDestroyBuffer              vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory             vkAllocateMemory;
    PFN_vkFreeMemory                 vkFreeMemory;
    PFN_vkBindBufferMemory           vkBindBufferMemory;
    PFN_vkMapMemory                  vkMapMemory;
    PFN_vkUnmapMemory                vkUnmapMemory;
    PFN_vkFlushMappedMemoryRanges    vkFlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges;
    PFN_vkCreateShaderModule         vkCreateShaderModule;
    PFN_vkDestroyShaderModule        vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout  vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout       vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout      vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines     vkCreateComputePipelines;
    PFN_vkDestroyPipeline            vkDestroyPipeline;
    PFN_vkCreateDescriptorPool       vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool      vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool        vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets     vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets       vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool          vkCreateCommandPool;
    PFN_vkDestroyCommandPool         vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers     vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers         vkFreeCommandBuffers;
    PFN_vkResetCommandBuffer         vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer         vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer           vkEndCommandBuffer;
    PFN_vkCmdBindPipeline            vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets      vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants           vkCmdPushConstants;
    PFN_vkCmdDispatch                vkCmdDispatch;
    PFN_vkCmdCopyBuffer              vkCmdCopyBuffer;
    PFN_vkCmdPipelineBarrier         vkCmdPipelineBarrier;

    VkInstance       inst;
    VkPhysicalDevice phys;
    VkDevice         dev;
    VkQueue          queue;
    pk_lock         *q_lock;     /* serializes queue submits across threads */
    uint32_t         qfam;
    uint32_t         api_version;
    uint32_t         dev_type;
    uint32_t         subg_size;
    uint32_t         max_ssbo_range;
    uint64_t         vram_bytes;
    int              is_unified;
    uint32_t         dev_mem_type;
    uint32_t         dev_mem_flags;
    uint32_t         host_mem_type;
    uint32_t         host_mem_flags;

    int              has_dot4x8;
    int              has_fp16;
    int              has_coop_f16;
    int              has_subg_ctrl;
    int              tier;       /* selected PK_VK_TIER_* */
    int              exact_t2;   /* 1 if Tier 2 verified 0 bit-diffs vs ref */

    /* Reusable transfer staging command resources (protected by q_lock) */
    VkCommandPool    xfer_pool;
    VkCommandBuffer  xfer_cmd;
    VkFence          xfer_fen;

    pk_gpu_info      info;
} pk_vk_ctx;

/* Probe & singleton device access */
void       pk_vk_probe(pk_gpu_info *out);
pk_vk_ctx *pk_vk_acquire(int mode, pk_gpu_info *info_out);

/* Buffer & pipeline helpers */
int  pk_vk_buf_alloc(pk_vk_ctx *c, pk_vk_buf *b, VkDeviceSize size, VkFlags usage, int host_visible);
void pk_vk_buf_free(pk_vk_ctx *c, pk_vk_buf *b);
int  pk_vk_buf_upload(pk_vk_ctx *c, pk_vk_buf *dst, const void *src, VkDeviceSize size, VkDeviceSize dst_off);
int  pk_vk_buf_download(pk_vk_ctx *c, void *dst, pk_vk_buf *src, VkDeviceSize size, VkDeviceSize src_off);

int  pk_vk_pipe_create(pk_vk_ctx *c, pk_vk_pipe *p, const uint32_t *spv, size_t spv_bytes,
                       uint32_t n_bindings, uint32_t pc_size, uint32_t req_subg);
void pk_vk_pipe_free(pk_vk_ctx *c, pk_vk_pipe *p);

/* Barrier helper inside a recorded command buffer */
void pk_vk_barrier_compute(pk_vk_ctx *c, VkCommandBuffer cmd);

/* Model cache cleanup */
void pk_vk_model_release(const pk_model *m);

/* Parakeet & Diarization encoder handles (implemented in vk_parakeet.c / vk_diar.c) */
typedef struct pk_vk_asr  pk_vk_asr;
typedef struct pk_vk_diar pk_vk_diar;

pk_vk_asr  *pk_vk_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_vk_asr_free(pk_vk_asr *g);
int         pk_vk_asr_info(const pk_vk_asr *g, pk_gpu_info *out);
uint32_t    pk_vk_asr_encode(pk_vk_asr *g, const float *s5, const float *pe, uint32_t T3,
                             float *x_out, float *jenc_out);

pk_vk_diar *pk_vk_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_vk_diar_free(pk_vk_diar *g);
int         pk_vk_diar_info(const pk_vk_diar *g, pk_gpu_info *out);
int         pk_vk_diar_step(pk_vk_diar *g, const float *in, uint32_t T, float *prob_out);

#endif /* PK_VK_INTERNAL_H */
