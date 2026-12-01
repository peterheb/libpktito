# Vulkan across the lab: Intel, AMD, NVIDIA, and Qualcomm (Linux & Windows)

Follow-up to [VULKAN_PI5.md](VULKAN_PI5.md), measured on 2026-11-30 and
2026-12-01 across 12 lab machines using the same five precompiled SPIR-V compute
shaders (56 KB total, compiled once on `pi16gb` with `glslangValidator 15.1`
`--target-env vulkan1.3`) and lazy `dlopen("libvulkan.so.1")` / `vulkan-1.dll`
loading — zero vendor SDKs on any target machine.

## Board matrix and Vulkan capabilities

| board                     | OS / CPU                               | GPU & Vulkan driver                                | API                   | init       | Tier 1 (`coop_matrix`)                              | Tier 2 (`dot4x8`)          | memory                                   |
| ------------------------- | -------------------------------------- | -------------------------------------------------- | --------------------- | ---------- | --------------------------------------------------- | -------------------------- | ---------------------------------------- |
| `evo1`                    | Ubuntu / Ryzen AI MAX+ 395 (16c Zen 5) | AMD Radeon 8060S Strix Halo (Mesa 25.2.8 RADV)     | 1.4                   | 32 ms      | Yes (`16x16x16` i8 & f16, wave32)                   | Yes                        | Unified (83 GiB `DVCoh`)                 |
| `DGX Spark`               | Ubuntu arm64 / 20c Grace               | NVIDIA GB10 Blackwell (580.178)                    | 1.4.3                 | 372 ms     | Yes (`16x16x32` i8, `16x16x16` f16)                 | Yes                        | Unified `HOST_CACHED`                    |
| `razer17.local`           | Win11 / Core i7-12800H (14c ADL)       | GPU0 NVIDIA RTX 3060 Laptop (6 GiB) + GPU1 Iris Xe | 1.4.341 / **1.2.201** | 40 / 24 ms | GPU0: Yes (`16x16x32` i8, `16x16x16` f16)           | GPU0: Yes / GPU1: No (1.2) | Discrete VRAM (12.6 GB/s PCIe) / Unified |
| `vivobook`                | Win11 / Ryzen AI 9 365 (10c Zen 5/5c)  | AMD Radeon 880M 12-CU RDNA 3.5 (Adrenalin)         | 1.3.302               | 289 ms     | Yes (`16x16x16` i8 & f16, wave32)                   | Yes                        | Unified `HOST_CACHED`                    |
| `surface8`                | Win11 / Core i7-1185G7 (4c/8t TGL)     | Intel Iris Xe 96 EU (Intel Win)                    | 1.4.323               | 22 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                    |
| `storage1` (`i9-12900HK`) | Ubuntu / Core i9-12900HK (14c ADL)     | Intel Iris Xe 96 EU (Mesa 26.0.8 ANV)              | 1.4.3                 | 36 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                    |
| `hopper0`                 | Ubuntu / Ryzen 7 PRO 4750G (8c Zen 2)  | AMD Renoir Vega 8 GCN5 (Mesa 26.0.8 RADV\*)        | 1.4.335               | 25 ms      | No                                                  | No (FP16 only)             | Unified                                  |
| `x2elite.local`           | Win11 ARM / Snapdragon X2 Elite        | Qualcomm Adreno X2-85 (QCOM 32.0.146)              | 1.4.2                 | 283 ms     | Yes (`64x64x32` i8, `64x64x16` f16)                 | Yes                        | Unified `HOST_CACHED`                    |
| `desktop-9bulfme`         | Win11 / Core 3 304 (1P+4E WCL)         | Intel Graphics 2-Xe (Intel Win 32.0.101.9033)      | 1.4.356               | 36 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                    |
| `nucboxg5`                | Win11 / Intel N97 (4E ADL-N)           | Intel UHD Graphics 24 EU (Intel Win 31.0.101.3417) | 1.3.224               | 70 ms      | No                                                  | Yes (DP4A)                 | Unified `HOST_CACHED`                    |
| `pi16gb`                  | Debian arm64 / 4× Cortex-A76           | VideoCore VII `V3D 7.1` (Mesa 26.2.7\*)            | 1.3.3                 | 49 ms      | No                                                  | Yes (`v8dot`)              | Uncached CMA                             |
| `.87.181`                 | Ubuntu 22.04 / Ryzen 7 5700X           | 2× NVIDIA RTX A4000 (`nvidia-580-server`)          | None                  | —          | Headless server, no Vulkan ICD (14.2/16.4 GiB busy) | —                          | —                                        |
| `armlet`                  | Win11 ARM / Snapdragon 7c              | Qualcomm Adreno 618                                | None                  | —          | `vkCreateInstance = -9` (`INCOMPATIBLE_DRIVER`)     | —                          | —                                        |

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

| board                              | CPU `gemmbench` (`qb=32`)                            | GPU Tier 2 `PK_Q8` (`qb=32`)                               | GPU Tier 1 (`coop_matrix`)                                         | GPU Tier 3 FP16                                      | GPU FP32 (`1024×1024`)         | Tier 2 vs `backend/ref`              |
| ---------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------------- | ------------------------------ | ------------------------------------ |
| **Strix Halo (`evo1`)**            | 1,198 / 1,216 GMAC/s (`avx512-vnni`, 16t)            | **9,503 / 10,073 GMAC/s** (`0.160 ms`, **8.0× CPU**)       | 3,451 i8\* / 5,181 f16                                             | —                                                    | **3,197 GFMAC/s** (6.4 TFLOPS) | **0 / 32,768 bit-diffs**             |
| **DGX Spark (`GB10`)**             | 1,210 GMAC/s (`neon-sve`, 20t)                       | **9,324 / 7,204 GMAC/s** (`0.173 ms`, **7.7× CPU**)        | **9,765 i8** / **10,108 f16** (`0.159 ms`, **8.0× CPU**)           | —                                                    | **2,096 GFMAC/s** (4.2 TFLOPS) | **0 / 32,768 bit-diffs**             |
| **Razer 17 (`RTX 3060` dGPU)**     | 98 / 91 GMAC/s\*\*\* (`i7-12800H`, ~450 unthrottled) | **3,605 / 3,774 GMAC/s** (`0.427 ms`, **~8× unthrottled**) | **5,468 / 5,486 i8** / **6,177 f16** (`0.261 ms`, **12.4 TFLOPS**) | GPU1 Iris Xe: 433                                    | **789 GFMAC/s** (GPU1: 291)    | **0 / 32,768 bit-diffs**             |
| **Vivobook (`Radeon 880M`)**       | 588 / 631 GMAC/s (`avx512-vnni`, 10t)                | **1,572 / 1,600 GMAC/s** (`1.006 ms`, **2.6×–6.7× CPU**)   | **2,702 / 3,247 i8** / 1,737 f16 (`0.496 ms`, **4.6×–10.6× CPU**)  | —                                                    | **870 GFMAC/s** (1.74 TFLOPS)  | **0 / 32,768 bit-diffs**             |
| **Surface Pro 8 (`surface8`)**     | 550 / 527 GMAC/s (`avx512-vnni`, 8t)                 | **1,122 / 1,179 GMAC/s** (`1.366 ms`, **2.0×–3.2× CPU**)   | N/A                                                                | 439 GFMAC/s                                          | **291 GFMAC/s**                | **0 / 32,768 bit-diffs**             |
| **`storage1` (`i9-12900HK`)**      | 436 / 466 GMAC/s (`avx2-vnni`, 14t)                  | **861 / 891 GMAC/s** (`1.81 ms`, **2.0×–2.6× CPU**)        | N/A                                                                | —                                                    | **309 GFMAC/s**                | **0 / 32,768 bit-diffs**             |
| **Ryzen 4750G (`hopper0`)**        | 348 / 312 GMAC/s (`avx2`, 8t)                        | N/A (`dot4x8=0`)                                           | N/A                                                                | **887 / 915 GFMAC/s** (`1.76 ms`, **2.6×–2.9× CPU**) | **448 GFMAC/s** (0.90 TFLOPS)  | N/A (FP16 opt-in)                    |
| **Snapdragon X2 Elite**            | ~850 GMAC/s (95× RT CPU; 222× RT QNN)                | 374 GMAC/s (`4.31 ms`)                                     | 514 (`qb=32`) / **3,927 i8** (`qb=K`, **4.6× CPU**)                | —                                                    | **281 GFMAC/s**                | **15,426 / 32,768 diffs** (`1.5e-5`) |
| **Core 3 304 (`desktop-9bulfme`)** | ~280–300 GMAC/s eq. (`avx2-vnni`, 5t\*\*)            | **267 / 263 GMAC/s** (`6.03 ms`, **~0.9×–1.0× CPU**)       | N/A                                                                | 215 GFMAC/s                                          | **139 GFMAC/s**                | **0 / 32,768 bit-diffs**             |
| **Intel N97 (`nucboxg5`)**         | Not measured\*\* (`avx2-vnni`, 4E)                   | **202 / 206 GMAC/s** (`7.81 ms`)                           | N/A                                                                | 84 GFMAC/s                                           | **65 GFMAC/s**                 | **0 / 32,768 bit-diffs**             |
| **Pi 5 (`V3D 7.1`)**               | 203.5 GMAC/s (`neon-dp-a76`, 4t)                     | 27.6 native / 37.4 repacked (**5.4×–7.4× slower**)         | N/A                                                                | —                                                    | 9.8 GFMAC/s                    | 1-ULP diff (no HW FMA)               |

Two numbers in `FF-up / FF-dn` columns are `4096×1024 T=384` and
`1024×4096 T=384`. QKV/O (`1024×1024 T=384`) speedups are even larger on thin
laptops (`vivobook`: `285 GMAC/s` CPU vs **1,922 GMAC/s** Tier 2 / **3,028
GMAC/s** Tier 1 = **6.7× / 10.6× CPU**; `surface8`: `305 GMAC/s` CPU vs **988
GMAC/s** Tier 2 = **3.24× CPU**).

\* **RADV vs. Adrenalin compiler finding:** the exact same
`gemm_coop_tiled_i8.spv` binary (which unpacked `uint` into four scalar `int8_t`
LDS stores per thread) hit **282 GMAC/s per CU** on AMD Windows Adrenalin
(`vivobook`, 12 CU → 3,385 GMAC/s, **2× faster than Tier 2**), vs only 86–110
GMAC/s per CU on Linux Mesa 25.2.8 RADV (`evo1`, 40 CU → 3,451–4,417 GMAC/s).
Using 32-bit LDS stores in Tier 1 should unlock **>11 TMAC/s (22+ TOPS)** of
WMMA on Strix Halo RADV; meanwhile Tier 2 `dot4x8` already hits **10.07 TMAC/s**
bit-exact there.

\*\* Windows 11 Smart App Control blocked our unsigned `gemmbench.exe` on
`desktop-9bulfme` and `nucboxg5`. Core 3 304 CPU throughput is inferred from
[backend/avx2/CLIMB.md](../backend/avx2/CLIMB.md) (`5.71 s` vs `i9-12900HK`'s
`3.67 s` on the same 10-minute benchmark → ~0.64× of `i9-12900HK`).

\*\*\* `razer17.local`'s CPU was thermally/power-throttled to `2.4 GHz`
post-boot (`98 / 91 GMAC/s` at 14t, `93 / 85` at 6t); even compared against an
unthrottled Alder Lake H-series CPU (`~450 GMAC/s`), the RTX 3060 Laptop GPU is
**~8× faster bit-exact** and **~12×–14× faster on Tensor Cores**.

### Discrete VRAM & PCIe staging overhead (`razer17.local`, RTX 3060 Laptop)

- `1.5 MB` upload (30 s Parakeet mel chunk, H2D): **`0.167 ms`**
- `1.5 MB` download (30 s encoder output, D2H): **`0.163 ms`**
- `16 MB` sustained H2D bandwidth: **`12.56 GB/s`** (PCIe 4.0 x8)
- **Verdict:** **`0.33 ms` total PCIe overhead per 30 s audio chunk** — under
  0.5% of chunk compute once the ~600 MB model weights are uploaded to VRAM at
  model-load time.

### Nemotron-3 Diar shapes (`T=684`)

| board                              | Diar FF-up `2048×512`                           | Diar FF-dn `512×2048`                           | Diar QKV/O `512×512`                        | Diar Att `P·V` 8h FP32 `512×688` |
| ---------------------------------- | ----------------------------------------------- | ----------------------------------------------- | ------------------------------------------- | -------------------------------- |
| **Strix Halo (`evo1`)**            | **9,682 GMAC/s (`0.074 ms`)** _(T2)_            | **8,773 GMAC/s (`0.082 ms`)** _(T2)_            | **6,652 GMAC/s (`0.027 ms`)** _(T2)_        | **2,887 GFMAC/s (`0.083 ms`)**   |
| **DGX Spark (`GB10`)**             | **4,936 GMAC/s (`0.145 ms`)** _(T2)_            | —                                               | **3,107 GMAC/s (`0.058 ms`)** _(T2)_        | **1,705 GFMAC/s (`0.141 ms`)**   |
| **Razer 17 (`RTX 3060`)**          | **4,514** _(T1)_ / **3,480** _(T2, `0.206 ms`)_ | **4,278** _(T1)_ / **3,253** _(T2)_             | **2,556** _(T1)_ / **1,964** _(T2)_         | **786 GFMAC/s (`0.307 ms`)**     |
| **Vivobook (`Radeon 880M`)**       | **3,109** _(T1)_ / **1,899** _(T2, `0.378 ms`)_ | **3,385** _(T1, `0.212 ms`)_ / **1,876** _(T2)_ | **2,236** _(T1)_ / **1,531** _(T2)_         | **849 GFMAC/s (`0.284 ms`)**     |
| **Surface Pro 8 (`surface8`)**     | **1,059 GMAC/s (`0.677 ms`)** _(T2)_            | **1,111 GMAC/s (`0.646 ms`)** _(T2)_            | **796 GMAC/s (`0.225 ms`)** _(T2)_          | **283 GFMAC/s (`0.852 ms`)**     |
| **`storage1` (`i9-12900HK`)**      | **798 GMAC/s (`0.899 ms`)** _(T2)_              | —                                               | **572 GMAC/s (`0.314 ms`)** _(T2)_          | **289 GFMAC/s (`0.833 ms`)**     |
| **Ryzen 4750G (`hopper0`)**        | **824 GFMAC/s (`0.87 ms`)** _(T3 FP16)_         | —                                               | —                                           | **439 GFMAC/s**                  |
| **Snapdragon X2 Elite**            | **2,023 GMAC/s (`0.355 ms`)** _(T1 `qb=K`)_     | —                                               | **1,676 GMAC/s (`0.107 ms`)** _(T1 `qb=K`)_ | **268 GFMAC/s (`0.900 ms`)**     |
| **Core 3 304 (`desktop-9bulfme`)** | 263 GMAC/s (`2.73 ms`) _(T2)_                   | 270 GMAC/s (`2.65 ms`) _(T2)_                   | 262 GMAC/s (`0.686 ms`) _(T2)_              | 129 GFMAC/s (`1.865 ms`)         |
| **Intel N97 (`nucboxg5`)**         | 196 GMAC/s (`3.67 ms`) _(T2)_                   | 206 GMAC/s (`3.48 ms`) _(T2)_                   | 196 GMAC/s (`0.915 ms`) _(T2)_              | 64 GFMAC/s (`3.781 ms`)          |
| **Pi 5 (`V3D 7.1`)**               | 23.2 GMAC/s (`30.9 ms`) _(T2)_                  | —                                               | 25.4 GMAC/s (`7.1 ms`) _(T2)_               | 4.0 GFMAC/s/h (`7.61 ms/h`)      |

## Key engineering takeaways

1. **One 15 KB bit-exact Tier 2 shader (`gemm_q8_t2.spv`) works across 8 out of
   8 tested Intel, AMD, and NVIDIA drivers (Linux & Windows) with zero weight
   repacking.** Across Intel Linux (`ANV`), Intel Windows (3 generations: Iris
   Xe, UHD, Xe3), AMD Linux (`RADV` Strix Halo), AMD Windows (`Adrenalin` Radeon
   880M), NVIDIA Linux (`580.178` GB10), and NVIDIA Windows (RTX 3060 Laptop),
   the exact same binary produced **`0 / 32,768` bit-diffs against `backend/ref`
   (`qb=32`, `fmaf`)** while beating fast CPUs by **2×–8.3×**:
   - **8.0×–8.3×** vs 16-core Zen 5 `avx512-vnni` on Strix Halo (**10.07 TMAC/s**).
   - **~8×** vs Alder Lake H-series on RTX 3060 Laptop (**3.77 TMAC/s**; **12×–14×**
     on Tensor Cores), with only **`0.33 ms`** PCIe overhead per 30 s chunk.
   - **7.7×** vs 20-core Grace `neon-sve` on DGX Spark GB10 (**9.32 TMAC/s**).
   - **2.5×–6.7×** vs 10-core Zen 5/5c `avx512-vnni` on Vivobook Radeon 880M
     (**1.60–1.92 TMAC/s**; **4.6×–10.6×** via Tier 1 WMMA at **3.38 TMAC/s**).
   - **2.0×–3.2×** vs Tiger Lake `avx512-vnni` on Surface Pro 8 (**1.18 TMAC/s**)
     and Alder Lake `avx2-vnni` on `storage1` (**891 GMAC/s**).
2. **A ~5 ms startup probe + per-device `apiVersion` guard are mandatory.**
   - **Pi 5 (`V3D 7.1`):** GPU is 5.4×–7.4× slower than CPU and lacks HW FMA.
   - **Core 3 304 (`desktop-9bulfme`):** Modern 5-core `avx2-vnni` CPU (~290
     GMAC/s) slightly beats its tiny 2-Xe-core iGPU (267 GMAC/s).
   - **Multi-GPU Windows laptops (`razer17.local`):** `vkEnumeratePhysicalDevices`
     lists GPU0 RTX 3060 (Vulkan `1.4.341`) alongside GPU1 Intel Iris Xe (OEM
     driver `30.0.101.1298` stuck on Vulkan `1.2.201`). Checking `apiVersion`
     before chaining Vulkan 1.3 structs and picking the fastest GPU cleanly
     selected the RTX 3060 without crashing on GPU1.
3. **Even older AMD GCN/Vega iGPUs (`hopper0`, Ryzen 4750G) win 2.6×–2.9× via
   Tier 3 FP16.** Despite lacking both `dot4x8` and `coop_matrix`, the 11 KB
   `gemm_fp16_t3.spv` shader hit **915 GFMAC/s (1.83 TFLOPS)** vs `312–348`
   GMAC/s on the 8-core Zen 2 CPU. Because FP16 is not bit-exact with `PK_Q8`,
   it belongs behind an opt-in accuracy gate (like ANE/QNN), whereas Tier 2
   `PK_Q8` satisfies `pktito`'s default bit-exact contract on Intel, AMD, and
   NVIDIA.
4. **Qualcomm Snapdragon Windows is split and non-bit-exact:**
   - Older Snapdragon 7c (`armlet`) has no Vulkan ICD (`vkCreateInstance = -9`).
   - Snapdragon X2 Elite (`x2elite.local`) ships native Vulkan 1.4 with fast
     `coop_matrix` (**3,927 GMAC/s** at `qb=K`), **but** its Tier 2 `dot4x8`
     shader had `15,426 / 32,768` bit-diffs (`max_abs = 1.526e-5`) against
     `fmaf`, its `qb=32` `coop_matrix` dropped to `514 GMAC/s`, and
     `gemm_coop_f16.spv` failed pipeline creation with `VK_ERROR_UNKNOWN (-13)`.
     On Qualcomm laptops, `pktito`'s existing QNN NPU path (`222× RT`) already
     dominates.
5. **Lazy `dlopen` / `LoadLibrary` fallback is non-negotiable:** headless Linux
   servers (`pi16gb`, `hopper0`, `.87.181`) and older Windows ARM (`armlet`)
   either omit `libvulkan` / ICDs or return `VK_ERROR_INCOMPATIBLE_DRIVER`.
   Quietly falling back to the CPU handles all of them with zero dependencies.
