# Vulkan across the lab: Intel, NVIDIA, and Qualcomm (Windows ARM)

Follow-up to [VULKAN_PI5.md](VULKAN_PI5.md), measured on 2026-11-30 using the
exact same four SPIR-V compute shaders (36 KB total, compiled once on `pi16gb`
with `glslangValidator 15.1 --target-env vulkan1.3`) and lazy
`dlopen("libvulkan.so.1")` / `vulkan-1.dll` loading — zero vendor SDKs and zero
package installs on any target machine.

## Board reachability and Vulkan stacks

| board                   | status       | GPU & Vulkan driver                                  | API   | Tier 1 (`coop_matrix`)              | Tier 2 (`dot4x8`) | unified `HOST_CACHED` |
| ----------------------- | ------------ | ---------------------------------------------------- | ----- | ----------------------------------- | ----------------- | --------------------- |
| `i9-12900HK` (`.119`)   | Online       | Intel Iris Xe ADL GT2 (Mesa 26.0.8 ANV, Ubuntu)      | 1.4.3 | No                                  | Yes (DP4A)        | Yes (22.9 GiB)        |
| `DGX Spark` (`.87.93`)  | Online       | NVIDIA GB10 Blackwell (580.178, Ubuntu arm64)        | 1.4.3 | Yes (`16x16x32 i8`, `16x16x16 f16`) | Yes               | Yes (91.3 GiB)        |
| `x2elite.local`         | Online       | Qualcomm Adreno X2-85 (Native QCOM 32.0.146, Win11)  | 1.4.2 | Yes (`64x64x32 i8`, `64x64x16 f16`) | Yes               | Yes (15.8 GiB)        |
| `armlet` (`.185`)       | Online       | Qualcomm Adreno 618 (Snapdragon 7c, Win11 ARM)       | None  | —                                   | —                 | `vkCreateInstance=-9` |
| `pi16gb` (Pi 5)         | Online       | VideoCore VII `V3D 7.1` (Mesa 26.2.7, Debian)        | 1.3.3 | No                                  | Yes (`v8dot`)     | No (uncached)         |
| `surface8.local`        | **Offline**  | Intel Iris Xe TGL (`i7-1185G7`, Win11)               | —     | —                                   | —                 | Needs wake            |
| AMD RDNA / Strix Halo   | **Unlisted** | Not in `CLAUDE.local.md`                             | —     | —                                   | —                 | —                     |

### Snapdragon on Windows: split answer

- **Older Snapdragon Windows (Snapdragon 7c / Adreno 618 on `armlet`):**
  `C:\Windows\System32\vulkan-1.dll` is present, but Qualcomm's driver does not
  ship a Vulkan ICD (`vkCreateInstance` returns `-9`,
  `VK_ERROR_INCOMPATIBLE_DRIVER`). Without Microsoft's Store "OpenCL, OpenGL,
  and Vulkan Compatibility Pack" (`vulkan_dzn.dll`), lazy loading fails cleanly
  and falls back to CPU.
- **Snapdragon X2 Elite (`x2elite.local`, Adreno X2-85, Windows 11 26H1):**
  Ships a **native Qualcomm Proprietary Vulkan 1.4 driver** out of the box
  (`C:\Windows\System32\vulkan-1.dll` + `vulkaninfo.exe`), with 15.8 GiB of
  zero-copy `HOST_CACHED` unified memory, hardware `dotPacked4x8`, and
  `VK_KHR_cooperative_matrix` supporting `64x64x32 (i8*i8+i32->i32)`,
  `64x32x32`, `64x16x32`, `64x64x16 (f16)`, and `64x64x8 (f32)`.

## Measured GEMM throughput: CPU vs. Vulkan GPU

All Linux/Windows Vulkan runs used the exact same compiled `.spv` binaries:
- **Tier 2 (`gemm_q8_t2.spv`, 15 KB):** 64×64 shared-memory-tiled `dotPacked4x8EXT`,
  reading `.pkf` `PK_Q8` weights directly with **zero repacking** and exact
  `qb=32` `fma()` scaling.
- **Tier 1 (`gemm_coop_i8_qb32.spv` / `gemm_coop_i8_qbk.spv`, 6 KB each):**
  `VK_KHR_cooperative_matrix` parameterized by specialization constants for
  tile size and subgroup size (1 subgroup per workgroup, no shared-memory
  input staging yet).
- **FP32 (`gemm_f32_t2.spv`, 9 KB):** 64×64 shared-memory-tiled FP32 GEMM.

### Parakeet FF-up (`4096x1024, T=384`) and Attention FP32

| board | CPU `gemmbench` (`qb=32`) | GPU Tier 2 (`PK_Q8`, `qb=32`) | GPU Tier 1 (`coop_matrix`) | GPU FP32 (`1024x1024 T=384`) | Tier 2 vs `backend/ref` |
| --- | --- | --- | --- | --- | --- |
| **DGX Spark (`GB10`)** | 1,210 GMAC/s (1.33 ms, 20t; 204× RT Parakeet) | **9,324 GMAC/s (0.173 ms)** *(7.7× CPU)* | 1,947 (`qb=32`) / 3,000 (`qb=K`) / 2,791 (f16) *(untiled 1-warp)* | **1,739 GFMAC/s (3.48 TFLOPS)** | **0 / 32,768 bit-diffs** |
| **Snapdragon X2 Elite** | ~850 GMAC/s (95.4× RT CPU; 222× RT QNN NPU) | 374 GMAC/s (4.31 ms) | 514 (`qb=32`) / **3,927 GMAC/s (0.410 ms, `qb=K`)** *(~4.6× CPU)* | **281 GFMAC/s (562 GFLOPS)** | max err `3.05e-5` vs f64 |
| **i9-12900HK (Iris Xe)** | 436–466 GMAC/s (3.45–3.70 ms; 79× RT Parakeet) | **861–891 GMAC/s (1.81–1.87 ms)** *(2.0×–2.6× CPU)* | N/A (`coop_mat=0`) | **309 GFMAC/s (619 GFLOPS)** | **0 / 32,768 bit-diffs** |
| **Pi 5 (`V3D 7.1`)** | 203.5 GMAC/s (7.91 ms; 17.4× RT Parakeet) | 27.6 native / 37.4 repacked GMAC/s *(5.4×–7.4× slower)* | N/A (`coop_mat=0`) | 9.8 GFMAC/s (19.5 GFLOPS) | 1-ULP diff (no HW FMA) |

### Nemotron-3 Diar shapes (`T=684`)

| board | Diar FF-up `2048x512` (Tier 2 / Tier 1 `qb=K`) | Diar QKV/O `512x512` (Tier 2 / Tier 1 `qb=K`) | Diar Att `P·V` 8h FP32 `512x688` |
| --- | --- | --- | --- |
| **DGX Spark (`GB10`)** | **4,936 GMAC/s (0.145 ms)** / 2,490 | **3,107 GMAC/s (0.058 ms)** / 2,684 | **1,705 GFMAC/s (0.141 ms)** |
| **Snapdragon X2 Elite** | 367 / **2,023 GMAC/s (0.355 ms)** | 360 / **1,676 GMAC/s (0.107 ms)** | **268 GFMAC/s (0.900 ms)** |
| **i9-12900HK (Iris Xe)** | **798 GMAC/s (0.899 ms)** / — | **572 GMAC/s (0.314 ms)** / — | **289 GFMAC/s (0.833 ms)** |
| **Pi 5 (`V3D 7.1`)** | 23.2 GMAC/s (30.9 ms) / — | 25.4 GMAC/s (7.1 ms) / — | 4.0 GFMAC/s/h (7.61 ms/h) |

## Key takeaways

1. **One 15 KB Tier 2 SPIR-V shader (`gemm_q8_t2.spv`) is already bit-exact
   (`0 / 32,768` bit-diffs against `backend/ref`) and reads `.pkf`'s `PK_Q8`
   weights with zero repacking** on both Intel Iris Xe (`891 GMAC/s`, **2×–3.3×
   faster than the 14-core i9-12900HK CPU**) and NVIDIA GB10 (`9,324 GMAC/s`,
   **7.7× faster than the 20-core Grace CPU**).
2. **Tier 1 (`VK_KHR_cooperative_matrix`) is essential on Qualcomm Adreno
   X2-85** (10× faster than Tier 2: **3,927 GMAC/s** vs 374 GMAC/s), **but**
   per-block-32 shared-memory dequant (`514 GMAC/s`) destroys the advantage —
   matching what `tools/ane/CLIMB.md` saw on Apple's Neural Engine, matrix
   engines want per-row scales (`qb=K`) or FP16 weights rather than block-32
   rescaling inside the inner loop.
3. **Real-world driver quirk confirmed immediately:** the exact same
   `gemm_coop_f16.spv` binary compiled and ran at 3.01 TFMAC/s on NVIDIA GB10,
   but failed `vkCreateComputePipelines` with `VK_ERROR_UNKNOWN (-13)` on
   Qualcomm's Windows Adreno driver.
4. **Init times:** Intel ANV `35.8 ms`, Adreno X2-85 `283 ms`, NVIDIA GB10
   `372 ms`; all three expose zero-copy `HOST_CACHED` unified memory.
