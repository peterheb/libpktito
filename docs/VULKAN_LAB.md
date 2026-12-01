# Vulkan across the lab: Intel, AMD, NVIDIA, and Qualcomm (Linux & Windows)

Follow-up to [VULKAN_PI5.md](VULKAN_PI5.md), measured on 2026-11-30 and
2026-12-01 across 13 lab machines (15 GPUs) using the same five precompiled
SPIR-V compute shaders (56 KB total, compiled once on `pi16gb` with
`glslangValidator 15.1 --target-env vulkan1.3`) and lazy
`dlopen("libvulkan.so.1")` / `vulkan-1.dll` loading — zero vendor SDKs on any
target machine.

## Board matrix and Vulkan capabilities

| board                     | OS / CPU                               | GPU & Vulkan driver                                    | API                   | init       | Tier 1 (`coop_matrix`)                              | Tier 2 (`dot4x8`)          | memory                                     |
| ------------------------- | -------------------------------------- | ------------------------------------------------------ | --------------------- | ---------- | --------------------------------------------------- | -------------------------- | ------------------------------------------ |
| `FIFTY90` (`9950x`)       | Win11 / Ryzen 9 9950X (16c Zen 5)      | GPU1 **NVIDIA RTX 5090** (32 GiB) + GPU0 AMD 2-CU iGPU | 1.4.351 / 1.4.315     | 61 / 74 ms | Both (`16x16x32` NV / `16x16x16` AMD)               | Both                       | Discrete VRAM (39.1 GB/s PCIe 5) / Unified |
| `evo1`                    | Ubuntu / Ryzen AI MAX+ 395 (16c Zen 5) | AMD Radeon 8060S Strix Halo (Mesa 25.2.8 RADV)         | 1.4                   | 32 ms      | Yes (`16x16x16` i8 & f16, wave32)                   | Yes                        | Unified (83 GiB `DVCoh`)                   |
| `DGX Spark`               | Ubuntu arm64 / 20c Grace               | NVIDIA GB10 Blackwell (580.178)                        | 1.4.3                 | 372 ms     | Yes (`16x16x32` i8, `16x16x16` f16)                 | Yes                        | Unified `HOST_CACHED`                      |
| `razer17.local`           | Win11 / Core i7-12800H (14c ADL)       | GPU0 NVIDIA RTX 3060 Laptop (6 GiB) + GPU1 Iris Xe     | 1.4.341 / **1.2.201** | 40 / 24 ms | GPU0: Yes (`16x16x32` i8, `16x16x16` f16)           | GPU0: Yes / GPU1: No (1.2) | Discrete VRAM (12.6 GB/s PCIe 4) / Unified |
| `vivobook`                | Win11 / Ryzen AI 9 365 (10c Zen 5/5c)  | AMD Radeon 880M 12-CU RDNA 3.5 (Adrenalin)             | 1.3.302               | 289 ms     | Yes (`16x16x16` i8 & f16, wave32)                   | Yes                        | Unified `HOST_CACHED`                      |
| `surface8`                | Win11 / Core i7-1185G7 (4c/8t TGL)     | Intel Iris Xe 96 EU (Intel Win)                        | 1.4.323               | 22 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                      |
| `storage1` (`i9-12900HK`) | Ubuntu / Core i9-12900HK (14c ADL)     | Intel Iris Xe 96 EU (Mesa 26.0.8 ANV)                  | 1.4.3                 | 36 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                      |
| `hopper0`                 | Ubuntu / Ryzen 7 PRO 4750G (8c Zen 2)  | AMD Renoir Vega 8 GCN5 (Mesa 26.0.8 RADV\*)            | 1.4.335               | 25 ms      | No                                                  | No (FP16 only)             | Unified                                    |
| `x2elite.local`           | Win11 ARM / Snapdragon X2 Elite        | Qualcomm Adreno X2-85 (QCOM 32.0.146)                  | 1.4.2                 | 283 ms     | Yes (`64x64x32` i8, `64x64x16` f16)                 | Yes                        | Unified `HOST_CACHED`                      |
| `desktop-9bulfme`         | Win11 / Core 3 304 (1P+4E WCL)         | Intel Graphics 2-Xe (Intel Win 32.0.101.9033)          | 1.4.356               | 36 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                      |
| `nucboxg5`                | Win11 / Intel N97 (4E ADL-N)           | Intel UHD Graphics 24 EU (Intel Win 31.0.101.3417)     | 1.3.224               | 70 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                      |
| `pi16gb`                  | Debian arm64 / 4× Cortex-A76           | VideoCore VII `V3D 7.1` (Mesa 26.2.7\*)                | 1.3.3                 | 49 ms      | No                                                  | Yes (`v8dot`)              | Uncached CMA                               |
| `.87.181`                 | Ubuntu 22.04 / Ryzen 7 5700X           | 2× NVIDIA RTX A4000 (`nvidia-580-server`)              | None                  | —          | Headless server, no Vulkan ICD (14.2/16.4 GiB busy) | —                          | —                                          |
| `armlet`                  | Win11 ARM / Snapdragon 7c              | Qualcomm Adreno 618                                    | None                  | —          | `vkCreateInstance = -9` (`INCOMPATIBLE_DRIVER`)     | —                          | —                                          |

\* Headless Linux images (`pi16gb`, `hopper0`) did not ship `libvulkan1` /
`mesa-vulkan-drivers` by default; packages were installed to measure them.
`.87.181` was left untouched to avoid disrupting its live server driver and
resident VRAM workloads.

## The five universal SPIR-V shaders (56 KB total)

1. **`gemm_q8_t2.spv` (15 KB) — Tier 2 bit-exact INT8:** 64×64 shared-memory
   tiled `dotPacked4x8EXT`, reading `.pkf`'s native `PK_Q8` weight layout
   directly with **zero weight repacking** and exact `qb=32` `fma()` scaling.
2. **`gemm_coop_tiled_i8.spv` (12 KB) — Tier 1 tiled `coop_matrix` INT8:**
   64×64 workgroup tile, 4× wave32 subgroups (`16×16×TILE_K`, spec constant
   `TILE_K=16` on AMD RDNA 3.5, `TILE_K=32` on NVIDIA; per-row `qb=K` scale).
   (Earlier 1-subgroup `gemm_coop_i8_qbk.spv` / `gemm_coop_i8_qb32.spv` used on
   Adreno X2-85's `64×64×32` tile.)
3. **`gemm_coop_tiled_f16.spv` (9 KB) — Tier 1 tiled `coop_matrix` FP16:**
   64×64 workgroup tile, `16×16×16` `f16→f32` (`VK_KHR_cooperative_matrix`).
4. **`gemm_fp16_t3.spv` (11 KB) — Tier 3 FP16 fallback:** 64×64 shared-memory
   tiled `f16vec2` GEMM for GPUs without `dot4x8` or `coop_matrix` (e.g. AMD
   Vega 8, or older OEM Vulkan 1.2 drivers like `razer17` GPU1).
5. **`gemm_f32_t2.spv` (9 KB) — FP32 Attention GEMM:** 64×64 shared-memory tiled
   FP32 GEMM.

## Measured GEMM throughput: CPU vs. Vulkan GPU

### Parakeet TDT 0.6B (`T=384`, 30 s chunk)

| board                              | CPU `gemmbench` (`qb=32`)                          | GPU Tier 2 `PK_Q8` (`qb=32`)                                | GPU Tier 1 (`coop_matrix`)                                                                          | GPU Tier 3 FP16                                      | GPU FP32 (`1024×1024`)              | Tier 2 vs `backend/ref`              |
| ---------------------------------- | -------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ---------------------------------------------------- | ----------------------------------- | ------------------------------------ |
| **`FIFTY90` (`RTX 5090` GPU1)**    | 1,159 / 1,139 GMAC/s (`avx512-vnni`, 16t; QKV 365) | **31,078 / 26,285 GMAC/s** (`0.052 ms`, **23×–47× CPU**)    | **51,705 / 50,019 i8** (`0.031 ms`, **103 TOPS**, **45×–72× CPU**) / **37,964 f16** (**76 TFLOPS**) | —                                                    | **6,728 GFMAC/s** (**13.5 TFLOPS**) | **0 / 32,768 bit-diffs**             |
| **`FIFTY90` (AMD 2-CU iGPU0)**     | _(same 9950X CPU: 1,159 GMAC/s)_                   | 411 / 415 GMAC/s (`3.88 ms`, **2.8× slower** — probe skips) | 319 / 333 i8 / 207 f16                                                                              | —                                                    | 131 GFMAC/s                         | **0 / 32,768 bit-diffs**             |
| **Strix Halo (`evo1`)**            | 1,198 / 1,216 GMAC/s (`avx512-vnni`, 16t)          | **9,503 / 10,073 GMAC/s** (`0.160 ms`, **8.0× CPU**)        | 3,451 i8\* / 5,181 f16                                                                              | —                                                    | **3,197 GFMAC/s** (6.4 TFLOPS)      | **0 / 32,768 bit-diffs**             |
| **DGX Spark (`GB10`)**             | 1,210 GMAC/s (`neon-sve`, 20t)                     | **9,324 / 7,204 GMAC/s** (`0.173 ms`, **7.7× CPU**)         | **9,765 i8** / **10,108 f16** (`0.159 ms`, **8.0× CPU**)                                            | —                                                    | **2,096 GFMAC/s** (4.2 TFLOPS)      | **0 / 32,768 bit-diffs**             |
| **Razer 17 (`RTX 3060` GPU0)**     | 98 / 91 GMAC/s\*\* (`i7-12800H`, ~450 unthrottled) | **3,605 / 3,774 GMAC/s** (`0.427 ms`, **~8× unthrottled**)  | **5,468 / 5,486 i8** / **6,177 f16** (`0.261 ms`, **12.4 TFLOPS**)                                  | GPU1 Iris Xe: 433                                    | **789 GFMAC/s** (GPU1: 291)         | **0 / 32,768 bit-diffs**             |
| **Vivobook (`Radeon 880M`)**       | 588 / 631 GMAC/s (`avx512-vnni`, 10t; QKV 285)     | **1,572 / 1,600 GMAC/s** (`1.006 ms`, **2.6×–6.7× CPU**)    | **2,702 / 3,247 i8** / 1,737 f16 (`0.496 ms`, **4.6×–10.6× CPU**)                                   | —                                                    | **870 GFMAC/s** (1.74 TFLOPS)       | **0 / 32,768 bit-diffs**             |
| **Surface Pro 8 (`surface8`)**     | 550 / 527 GMAC/s (`avx512-vnni`, 8t; QKV 305)      | **1,122 / 1,179 GMAC/s** (`1.366 ms`, **2.0×–3.2× CPU**)    | N/A                                                                                                 | 439 GFMAC/s                                          | **291 GFMAC/s**                     | **0 / 32,768 bit-diffs**             |
| **`storage1` (`i9-12900HK`)**      | 436 / 466 GMAC/s (`avx2-vnni`, 14t)                | **861 / 891 GMAC/s** (`1.81 ms`, **2.0×–2.6× CPU**)         | N/A                                                                                                 | —                                                    | **309 GFMAC/s**                     | **0 / 32,768 bit-diffs**             |
| **Ryzen 4750G (`hopper0`)**        | 348 / 312 GMAC/s (`avx2`, 8t)                      | N/A (`dot4x8=0`)                                            | N/A                                                                                                 | **887 / 915 GFMAC/s** (`1.76 ms`, **2.6×–2.9× CPU**) | **448 GFMAC/s** (0.90 TFLOPS)       | N/A (FP16 opt-in)                    |
| **Snapdragon X2 Elite**            | ~850 GMAC/s (95× RT CPU; 222× RT QNN)              | 374 GMAC/s (`4.31 ms`)                                      | 514 (`qb=32`) / **3,927 i8** (`qb=K`, **4.6× CPU**)                                                 | —                                                    | **281 GFMAC/s**                     | **15,426 / 32,768 diffs** (`1.5e-5`) |
| **Core 3 304 (`desktop-9bulfme`)** | **442 / 379 GMAC/s** (`avx2-vnni`, 5t; QKV 251)    | 267 / 263 GMAC/s (`6.03 ms`, **0.61×–0.69× — probe skips**) | N/A                                                                                                 | 215 GFMAC/s                                          | 139 GFMAC/s                         | **0 / 32,768 bit-diffs**             |
| **Intel N97 (`nucboxg5`)**         | 131 / 126 GMAC/s (`avx2-vnni`, 4t; QKV 109)        | **202 / 206 GMAC/s** (`7.81 ms`, **1.5×–1.9× CPU**)         | N/A                                                                                                 | 84 GFMAC/s                                           | 65 GFMAC/s                          | **0 / 32,768 bit-diffs**             |
| **Pi 5 (`V3D 7.1`)**               | 203.5 GMAC/s (`neon-dp-a76`, 4t)                   | 27.6 native / 37.4 repacked (**5.4×–7.4× slower**)          | N/A                                                                                                 | —                                                    | 9.8 GFMAC/s                         | 1-ULP diff (no HW FMA)               |

Two numbers in `FF-up / FF-dn` columns are `4096×1024 T=384` and
`1024×4096 T=384`. `desktop-9bulfme` and `nucboxg5` CPU numbers were measured
with Azure-signed `gemmbench.exe` under Windows 11 Smart App Control.

\* **RADV vs. Adrenalin compiler finding:** the exact same
`gemm_coop_tiled_i8.spv` binary (which unpacked `uint` into four scalar `int8_t`
LDS stores per thread) hit **282 GMAC/s per CU** on AMD Windows Adrenalin
(`vivobook`, 12 CU → 3,385 GMAC/s, **2× faster than Tier 2**), vs only 86–110
GMAC/s per CU on Linux Mesa 25.2.8 RADV (`evo1`, 40 CU → 3,451–4,417 GMAC/s).
Using 32-bit LDS stores in Tier 1 should unlock **>11 TMAC/s (22+ TOPS)** of
WMMA on Strix Halo RADV; meanwhile Tier 2 `dot4x8` already hits **10.07 TMAC/s**
bit-exact there.

\*\* `razer17.local`'s CPU was thermally/power-throttled to `2.4 GHz` post-boot
(`98 / 91 GMAC/s` at 14t, `93 / 85` at 6t); even compared against an unthrottled
Alder Lake H-series CPU (`~450 GMAC/s`), the RTX 3060 Laptop GPU is **~8× faster
bit-exact** and **~12×–14× faster on Tensor Cores**.

### Discrete VRAM & PCIe staging overhead

| machine / GPU                                 | 1.5 MB upload (H2D) | 1.5 MB download (D2H) | 16 MB sustained H2D | 30 s chunk PCIe cost |
| --------------------------------------------- | ------------------- | --------------------- | ------------------- | -------------------- |
| **`FIFTY90` (`RTX 5090`, PCIe 5.0 x16)**      | **`0.095 ms`**      | **`0.098 ms`**        | **`39.06 GB/s`**    | **`0.19 ms`**        |
| **`razer17.local` (`RTX 3060`, PCIe 4.0 x8)** | **`0.167 ms`**      | **`0.163 ms`**        | **`12.56 GB/s`**    | **`0.33 ms`**        |

Once model weights (~600 MB) are uploaded to `DEVICE_LOCAL` VRAM at model load
time (~15–50 ms once), per-chunk PCIe I/O is under `0.35 ms` (< 0.5% overhead).

### Nemotron-3 Diar shapes (`T=684`)

| board                              | Diar FF-up `2048×512`                                         | Diar FF-dn `512×2048`                           | Diar QKV/O `512×512`                              | Diar Att `P·V` 8h FP32 `512×688` |
| ---------------------------------- | ------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------- | -------------------------------- |
| **`FIFTY90` (`RTX 5090`)**         | **36,454** _(T1, `0.020 ms`)_ / **24,272** _(T2, `0.030 ms`)_ | **34,235** _(T1)_ / **19,937** _(T2)_           | **14,373** _(T1)_ / **11,349** _(T2, `0.016 ms`)_ | **5,809 GFMAC/s (`0.041 ms`)**   |
| **Strix Halo (`evo1`)**            | **9,682 GMAC/s (`0.074 ms`)** _(T2)_                          | **8,773 GMAC/s (`0.082 ms`)** _(T2)_            | **6,652 GMAC/s (`0.027 ms`)** _(T2)_              | **2,887 GFMAC/s (`0.083 ms`)**   |
| **DGX Spark (`GB10`)**             | **4,936 GMAC/s (`0.145 ms`)** _(T2)_                          | —                                               | **3,107 GMAC/s (`0.058 ms`)** _(T2)_              | **1,705 GFMAC/s (`0.141 ms`)**   |
| **Razer 17 (`RTX 3060`)**          | **4,514** _(T1)_ / **3,480** _(T2, `0.206 ms`)_               | **4,278** _(T1)_ / **3,253** _(T2)_             | **2,556** _(T1)_ / **1,964** _(T2)_               | **786 GFMAC/s (`0.307 ms`)**     |
| **Vivobook (`Radeon 880M`)**       | **3,109** _(T1)_ / **1,899** _(T2, `0.378 ms`)_               | **3,385** _(T1, `0.212 ms`)_ / **1,876** _(T2)_ | **2,236** _(T1)_ / **1,531** _(T2)_               | **849 GFMAC/s (`0.284 ms`)**     |
| **Surface Pro 8 (`surface8`)**     | **1,059 GMAC/s (`0.677 ms`)** _(T2)_                          | **1,111 GMAC/s (`0.646 ms`)** _(T2)_            | **796 GMAC/s (`0.225 ms`)** _(T2)_                | **283 GFMAC/s (`0.852 ms`)**     |
| **`storage1` (`i9-12900HK`)**      | **798 GMAC/s (`0.899 ms`)** _(T2)_                            | —                                               | **572 GMAC/s (`0.314 ms`)** _(T2)_                | **289 GFMAC/s (`0.833 ms`)**     |
| **Ryzen 4750G (`hopper0`)**        | **824 GFMAC/s (`0.87 ms`)** _(T3 FP16)_                       | —                                               | —                                                 | **439 GFMAC/s**                  |
| **Snapdragon X2 Elite**            | **2,023 GMAC/s (`0.355 ms`)** _(T1 `qb=K`)_                   | —                                               | **1,676 GMAC/s (`0.107 ms`)** _(T1 `qb=K`)_       | **268 GFMAC/s (`0.900 ms`)**     |
| **`FIFTY90` (AMD 2-CU iGPU)**      | 371 GMAC/s (`1.93 ms`) _(T2)_                                 | 389 GMAC/s (`1.84 ms`) _(T2)_                   | 361 GMAC/s (`0.496 ms`) _(T2)_                    | 170 GFMAC/s (`1.421 ms`)         |
| **Core 3 304 (`desktop-9bulfme`)** | 263 GMAC/s (`2.73 ms`) _(T2)_                                 | 270 GMAC/s (`2.65 ms`) _(T2)_                   | 262 GMAC/s (`0.686 ms`) _(T2)_                    | 129 GFMAC/s (`1.865 ms`)         |
| **Intel N97 (`nucboxg5`)**         | 196 GMAC/s (`3.67 ms`) _(T2)_                                 | 206 GMAC/s (`3.48 ms`) _(T2)_                   | 196 GMAC/s (`0.915 ms`) _(T2)_                    | 64 GFMAC/s (`3.781 ms`)          |
| **Pi 5 (`V3D 7.1`)**               | 23.2 GMAC/s (`30.9 ms`) _(T2)_                                | —                                               | 25.4 GMAC/s (`7.1 ms`) _(T2)_                     | 4.0 GFMAC/s/h (`7.61 ms/h`)      |

## Key engineering takeaways

1. **One 15 KB bit-exact Tier 2 shader (`gemm_q8_t2.spv`) works across 10 out of
   10 tested Intel, AMD, and NVIDIA drivers (Linux & Windows) with zero weight
   repacking.** Across Intel Linux (`ANV`), Intel Windows (3 generations: Iris
   Xe, UHD, Xe3), AMD Linux (`RADV` Strix Halo), AMD Windows (Radeon 880M + Zen
   5 2-CU iGPU), NVIDIA Linux (`580.178` GB10), and NVIDIA Windows (RTX 3060 +
   RTX 5090), the exact same binary produced **`0 / 32,768` bit-diffs against
   `backend/ref` (`qb=32`, `fmaf`)**:
   - **23×–47×** vs 16-core Zen 5 `avx512-vnni` on RTX 5090 (**31.1 TMAC/s**
     bit-exact; **51.7 TMAC/s / 103.4 TOPS** = **45×–72×** on Tier 1!).
   - **8.0×–8.3×** vs 16-core Zen 5 `avx512-vnni` on Strix Halo (**10.07 TMAC/s**).
   - **~8×** vs Alder Lake H-series on RTX 3060 Laptop (**3.77 TMAC/s**; **12×–14×**
     on Tensor Cores).
   - **7.7×** vs 20-core Grace `neon-sve` on DGX Spark GB10 (**9.32 TMAC/s**).
   - **2.5×–6.7×** vs 10-core Zen 5/5c `avx512-vnni` on Vivobook Radeon 880M
     (**1.60–1.92 TMAC/s**; **4.6×–10.6×** via Tier 1 WMMA at **3.38 TMAC/s**).
   - **2.0×–3.2×** vs Tiger Lake `avx512-vnni` on Surface Pro 8 (**1.18 TMAC/s**)
     and Alder Lake `avx2-vnni` on `storage1` (**891 GMAC/s**).
   - **1.5×–1.9×** even on a 12W Intel N97 mini-PC (`nucboxg5`: **206 GMAC/s**
     vs `126–131 GMAC/s` CPU)!
2. **Never pick `physicalDevices[0]`, and always run a ~5 ms startup probe +
   `apiVersion` guard.** Four machines in this lab prove every rule:
   - **`FIFTY90` (`9950x` + `RTX 5090`):** `pds[0]` is the tiny 2-CU AMD
     motherboard iGPU (`411 GMAC/s`, **2.8× slower than the CPU**), while
     `pds[1]` is the RTX 5090 (**51,705 GMAC/s** — **125× faster than
     `pds[0]`**!).
   - **Core 3 304 (`desktop-9bulfme`):** Modern 5-core Wildcat Lake `avx2-vnni`
     CPU (**442 / 379 GMAC/s**) cleanly beats its 2-Xe-core iGPU (`267 GMAC/s`,
     `0.61×–0.69×`).
   - **Pi 5 (`V3D 7.1`):** GPU (`27–37 GMAC/s`) is 5.4×–7.4× slower than CPU
     and lacks HW FMA.
   - **`razer17.local`:** Exposes GPU0 RTX 3060 (Vulkan `1.4.341`) alongside
     GPU1 Intel Iris Xe stuck on OEM Vulkan `1.2.201`. Checking `apiVersion`
     per device before chaining Vulkan 1.3 structs and benchmarking every GPU
     cleanly handles every multi-GPU machine.
3. **Even older AMD GCN/Vega iGPUs (`hopper0`, Ryzen 4750G) win 2.6×–2.9× via
   Tier 3 FP16** (**915 GFMAC/s** vs `312–348` GMAC/s CPU), behind an opt-in
   accuracy gate since FP16 is non-bit-exact.
4. **Qualcomm Snapdragon Windows is split and non-bit-exact:** Snapdragon 7c
   (`armlet`) has no Vulkan ICD (`-9`), while Snapdragon X2 Elite (`x2elite`)
   has `15,426 / 32,768` bit-diffs on Tier 2 (`max 1.5e-5`) and already has
   `pktito`'s faster QNN NPU path (`222× RT`).
5. **Lazy `dlopen` / `LoadLibrary` fallback is non-negotiable:** headless Linux
   servers (`pi16gb`, `hopper0`, `.87.181`) and older Windows ARM (`armlet`)
   lack Vulkan ICDs; quietly falling back to CPU keeps zero hard dependencies.
