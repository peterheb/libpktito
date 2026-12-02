# Vulkan GPU Backend — Engineering Record & Benchmarks

Opportunistic, zero-SDK, zero-hard-dependency Vulkan compute acceleration for
both **Parakeet TDT 0.6B** (`gpu/vk_parakeet.c`) and **Nemotron-3 Diarization**
(`gpu/vk_diar.c`), sitting behind the API-agnostic `gpu/gpu.h` facade (leaving
room for a future zero-runtime-DLL direct CUDA Driver API backend in `gpu/`).

## Design Goals & Constraints

1. **Zero build-time SDK:** `gpu/vk_min.h` declares only the Vulkan 1.2–1.4
   compute subset and extension structs (`VK_KHR_shader_integer_dot_product`,
   `VK_KHR_cooperative_matrix`, `VK_KHR_16bit_storage`, `VK_KHR_shader_float16_int8`).
   All 11 compute shaders live in `gpu/shaders/*.comp` and are precompiled to
   embedded SPIR-V word arrays in `gpu/shaders_spv.h` via `gpu/gen_spv.py`.
2. **Zero runtime dependency:** `gpu/vk_device.c` lazily opens `libvulkan.so.1`
   (`dlopen`) on Linux or `vulkan-1.dll` (`LoadLibraryA`) on Windows. Systems
   without Vulkan, headless servers, or GPUs slower than the host CPU quietly
   fall back to CPU `ref`/SIMD with no warnings or errors.
3. **On by default on Linux & Windows:** `VULKAN ?= 1` on Linux/Windows; `0`
   on macOS (`Darwin`, where SME2 + ANE dominate) and Android cross-builds.
   Override at build time with `VULKAN=0/1`, or at runtime with `--cpu` /
   `--gpu`, `PKTITO_GPU=0/1/2`, or `pk_asr_set_gpu` / `pk_diar_set_gpu`.
4. **Full introspection:** `pk_gpu_describe(&info)` (safe before loading any
   model) and per-instance `pk_asr_gpu` / `pk_diar_gpu` expose status, API,
   device, driver, tier, measured GMAC/s, and human-readable reason for
   `pktito-c info`, `pktito-c bench`, `pktito-c -v`, `pktito-server`, and
   `pktito-app`'s About dialog.

---

## Compute Tiers & Selection Policy

| Tier       | Shader             | Weight Format                         | VRAM (Parakeet / Diar) | Requirements                                                 |
| ---------- | ------------------ | ------------------------------------- | ---------------------- | ------------------------------------------------------------ |
| **Tier 1** | `gemm_f16_t1.comp` | FP16 unpacked `[R][K]`                | ~1,160 MB / ~197 MB    | `VK_KHR_cooperative_matrix` (16×16×16 FP16→FP32) + `float16` |
| **Tier 2** | `gemm_q8_t2.comp`  | Native `.pkf` `PK_Q8` (16-row panels) | ~580 MB / ~98.5 MB     | `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`)      |
| **Tier 3** | `gemm_f16_t3.comp` | FP16 transposed `[K][R]` (`f16vec2`)  | ~1,160 MB / ~197 MB    | Vulkan 1.2 + `storageBuffer16BitAccess` + `shaderFloat16`    |

### Tier 1 vs Tier 2 Crossover (`B=1` vs Batched `B=4`)

At single-chunk `B=1` (`T <= 383`), Parakeet is partly weight-bandwidth-bound
so Tier 2 (`PK_Q8`, 580 MB, half DRAM weight reads) narrowly edged Tier 1
(`FP16`, 1.16 GB) on Blackwell. Once `B <= 4` batching (`T <= 1,500`) shifts
Parakeet into the compute-bound regime, **Tier 1 (`coop_matrix`) wins cleanly
on every NVIDIA GPU** while **Tier 2 (`dot4x8`) wins decisively on AMD
RDNA 3.5** (where `g1` probes at ~0.55× of `g2`):

- RTX 5090 (`long300`, `B=4`): Tier 1 **0.148 s (2,040×)** vs Tier 2 0.171 s (1,766×)
- RTX A4000 (`test.wav` / `long300`, `B=4`): Tier 1 **0.119 s (505×) / 0.524 s (577×)** vs Tier 2 0.157 s (383×) / 0.596 s (507×)
- DGX Spark GB10 (`test.wav`, `B=4`): Tier 1 **0.103 s (584×)** vs Tier 2 0.110 s (546×)
- Strix Halo `evo1` (`test.wav` / `conv2`): Tier 2 **0.115 s (520×) / 0.059 s (1,016×)** vs Tier 1 0.172 s / 0.077 s

`gpu/vk_device.c` therefore picks whichever tier wins the probe (`g1 > g2`,
preferring Tier 2 on ties). If FP16 weights would exceed 85% of available
VRAM, both `vk_parakeet.c` and `vk_diar.c` step down automatically to compact
Tier 2.

### Calibrated Auto-Adoption Thresholds

Measured on `test.wav` across discrete and unified GPUs:

- **Discrete GPUs (`PK_VK_ADOPT_RATIO = 1.35`):** dedicated VRAM + TDP;
  RTX 5090 probes at `7.2–9.8×` and beats 16c 9950X by `1.76×–3.1×`.
- **Unified iGPUs (`PK_VK_ADOPT_RATIO_UNIFIED = 1.75`):** share DRAM bandwidth
  and package TDP with the CPU. Raising the unified threshold to `1.75×` keeps
  Radeon 880M (`vivobook`, `1.3–1.4×`, 0.542 s GPU vs 0.350 s 10c Zen 5 CPU),
  Iris Xe (`surface8`/`storage1`), and Core 3 304 (`desktop-9bulfme`) cleanly
  on their faster CPU backends, while adopting GB10 (`3.7–5.1×`), Strix Halo
  (`2.2–3.1×`), and Vega 8 (`2.2–3.1×`). Users can always force either side
  with `--gpu` or `--cpu`.

---

## Shader & Numerical Climb Log

1. **Cross-vendor 0-bit-diff quantization (`exact_div127`):** SPIR-V `FDiv`
   only guarantees 2.5 ULP, causing 1-ULP `amax / 127.0f` disagreements on
   AMD RADV/Adrenalin and Intel ANV/Windows drivers. Replacing `amax / 127.0`
   with a 10-line integer IEEE-754 mantissa division in `quant_cast.comp`,
   `layernorm.comp`, and `conv_glu_dw.comp` eliminated 100% of scale diffs
   across all 9 Linux + Windows GPUs (verified 0/500,400 diffs exhaustively).
2. **Blackwell FMA contraction fix (`gemm_q8_t2.comp`):** RTX 5090 fused
   `acc * sc + bias` into an FMA (1-ULP diff vs `backend/ref`). Adding
   `precise float v = acc[i][j] * sc;` restored 0 bit-diffs on RTX 5090.
3. **Eliminating register spilling in FlashAttention (`rel_attn.comp`,
   `rope_attn.comp`):** Dynamically-indexed `float o[8]` / `float o[4][8]`
   accumulators caused NVIDIA, AMD RDNA, AMD GCN, and Intel shader compilers
   to spill accumulators to local memory. Replacing them with explicit
   `vec4 o0a, o0b, o1a, o1b` registers cut `rel_attn` time by **3.4×–3.6×**
   across every architecture:
   - RTX 5090: `18.8 ms → 7.4 ms` (`test.wav` lifted `686× → 946×`)
   - Strix Halo (`evo1`): `31.3 ms → 9.3 ms`
   - Vega 8 (`hopper0`): `257 ms → 71 ms`
4. **Register-only `layernorm.comp` (`D <= 1024`):** Holding 4 elements per
   thread in registers shrank shared memory from 17 KB to 1 KB (boosting
   occupancy across Parakeet `D=1024` and Nemotron `D=512`), with explicit
   `barrier()`s after reading `s_red[0]` so warp 0 cannot race warps 1–7.
5. **Multi-chunk batching (`B <= 4`) + parallel overlapped CPU decoding
   (`core/asr.c`, `gpu/vk_parakeet.c`):**
   - On RTX 5090, `B=1` had ~12 ms fixed pipeline-barrier latency across 272
     barriers and launched only 96 workgroups on 170 SMs (`19.5 ms/chunk` at
     30 s vs `13.1 ms` at 3.2 s).
   - Packing `B <= 4` compatible-length chunks into one `vkQueueSubmit` (with
     shared `pos_emb(T3_max)` + per-slot `T0..T3` length masking in
     `rel_attn.comp` and `conv_glu_dw.comp`) cut RTX 5090 encoder time on
     5-minute `long300` (11 chunks) to **116.5 ms total (`10.1–11.1 ms/chunk`,
     2,600× real-time encoder)**.
   - Profiling immediately revealed that serial single-thread CPU TDT decoding
     was stalling the GPU for ~121 ms on `long300`. Adding 4 lightweight
     decoder workers (`a->gpu_dec[0..3]`, ~45 KB each) running inside
     `pk_pool_run` overlapped ALL `B` chunks' joint projection + TDT search
     in parallel behind the next GPU batch:
     - RTX 5090 `test.wav`: `0.063 s (956×) → 0.059 s (B=4 serial dec) →` **`0.054 s (1,103×)`**
     - RTX 5090 `long300`: `0.261 s (1,161×) → 0.253 s (B=4 serial dec) →` **`0.171 s (1,766×)`**
     - DGX Spark GB10 `test.wav`: `0.112 s (B=1) → 0.124 s (B=4 serial dec) →` **`0.110 s (546×)`**
   - Compact unified iGPUs (`unified && gpu_gmac < 4000`, e.g. Vega 8, Intel
     N97) automatically stay at `B=1` (`run_one`) to avoid L2 cache spilling.

---

## Shader Verification (`tests/vkcheck`, 10/10 GPUs)

Every compute shader (including uneven `B=3` batching `T = {37, 19, 7}` for
`conv_glu_dw` and `rel_attn`, NaN/Inf/edge quantization blocks, and `R=16`
diarizer `head_out` GEMM) passed against `backend/ref` on 10 live GPUs:

| Host              | GPU                                      | OS / Driver                       | Tiers      | `vkcheck` |
| ----------------- | ---------------------------------------- | --------------------------------- | ---------- | --------- |
| `FIFTY90`         | NVIDIA GeForce RTX 5090                  | Win11 / Vulkan 1.4.351 (discrete) | T1, T2, T3 | 80/80 ok  |
| `worker1`         | NVIDIA RTX A4000                         | Linux / Vulkan 1.4.312 (discrete) | T1, T2, T3 | 80/80 ok  |
| `DGX Spark`       | NVIDIA GB10                              | Linux / Vulkan 1.4.312 (unified)  | T1, T2, T3 | 80/80 ok  |
| `evo1`            | AMD Radeon Graphics (Strix Halo GFX1151) | Linux / Vulkan 1.4.318 (unified)  | T1, T2, T3 | 80/80 ok  |
| `vivobook`        | AMD Radeon 880M                          | Win11 / Vulkan 1.3.302 (unified)  | T1, T2, T3 | 80/80 ok  |
| `hopper0`         | AMD Radeon Graphics (Vega 8 RENOIR)      | Linux / Vulkan 1.4.335 (unified)  | T3         | 64/64 ok  |
| `storage1`        | Intel Iris Xe Graphics                   | Linux / Vulkan 1.4.335 (unified)  | T2, T3     | 72/72 ok  |
| `surface8`        | Intel Iris Xe Graphics                   | Win11 / Vulkan 1.4.323 (unified)  | T2, T3     | 72/72 ok  |
| `desktop-9bulfme` | Intel UHD (Core 3 304)                   | Win11 / Vulkan 1.4.356 (unified)  | T2, T3     | 72/72 ok  |
| `nucboxg5`        | Intel UHD Graphics (N97)                 | Win11 / Vulkan 1.3.224 (unified)  | T2, T3     | 72/72 ok  |

---

## Accuracy Verification

### Parakeet TDT 0.6B — Full 560-Recording Corpus WER (RTX 5090)

| Corpus                               | Backend / Tier                    | WER       | Errors / Words | Differ vs NeMo f32 | WER vs NeMo f32 |
| ------------------------------------ | --------------------------------- | --------- | -------------- | ------------------ | --------------- |
| **LibriSpeech 200** (`v2`, 26.5 min) | CPU `ref` (bit-exact)             | 1.51%     | 64 / 4,226     | 4 / 200            | 0.07%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T1** (`coop_matrix` f16) | **1.49%** | 63 / 4,226     | 5 / 200            | **0.05%**       |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T2** (`dot4x8` q8)       | **1.49%** | 63 / 4,226     | 4 / 200            | **0.05%**       |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T3** (`f16vec2`)         | **1.49%** | 63 / 4,226     | 4 / 200            | **0.05%**       |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | CPU `ref` (bit-exact)             | 4.42%     | 338 / 7,649    | 45 / 360           | 0.35%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T1** (`coop_matrix` f16) | 4.45%     | 340 / 7,649    | 46 / 360           | 0.42%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T2** (`dot4x8` q8)       | **4.37%** | 334 / 7,649    | 44 / 360           | 0.45%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T3** (`f16vec2`)         | 4.43%     | 339 / 7,649    | 42 / 360           | 0.39%           |

Encoder cosine similarity vs CPU `ref` on `test.wav`: mean `0.99988–0.99990`, 0 NaNs across all 3 tiers.

### Nemotron-3 Diarization — Parity on `tests/data/conv2.wav` (60 s, 92,032 probs)

- **Probability MAE vs CPU `ref`:** `0.00002` (Tier 2), `0.00003` (Tiers 1 & 3), 0 NaNs.
- **Decision flips (`p > 0.5`):** `0–3 / 92,032` (`0.00%–0.01%`).
- **Speaker turn diff vs `tests/data/conv2.speakers.txt`:** **0.000 s diff** (byte-for-byte identical) on RTX 5090 (T1, T2, T3), DGX Spark GB10 (T2), and Vega 8 (T3); 10 ms edge on one turn on Strix Halo (T2).
- **`tests/holdcheck` (9 streaming / held runs):** passed 9/9 on RTX 5090, GB10, Strix Halo, and Vega 8.

---

## End-to-End Speed Benchmarks (Best of 5)

### Parakeet TDT 0.6B (`parakeet-tdt-0.6b-v2`)

| Board                              | Host CPU               | Tier / Auto                  | Clip                | CPU Time (×RT)     | Vulkan GPU Time (×RT)              | GPU vs CPU |
| ---------------------------------- | ---------------------- | ---------------------------- | ------------------- | ------------------ | ---------------------------------- | ---------- |
| **RTX 5090** (Win11)               | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)            | `test.wav` (60 s)   | 0.131 s (457×)     | **0.055 s (1,092×)** (T2: 0.054 s) | **2.38×**  |
| **RTX 5090** (Win11)               | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)            | `long300` (302.5 s) | 0.301 s (1,004×)   | **0.148 s (2,040×)** (T2: 0.171 s) | **2.03×**  |
| **RTX A4000** (Linux)              | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)            | `test.wav` (60 s)   | 0.541 s (111×)     | **0.119 s (505×)** (T2: 0.157 s)   | **4.55×**  |
| **RTX A4000** (Linux)              | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)            | `long300` (302.5 s) | 0.739 s (409×)     | **0.524 s (577×)** (T2: 0.596 s)   | **1.41×**  |
| **DGX Spark GB10** (Linux)         | 20c Grace SVE+I8MM     | T1 / auto (`B=4`)            | `test.wav` (60 s)   | 0.115 s (520×)     | **0.103 s (584×)** (T2: 0.110 s)   | **1.12×**  |
| **Strix Halo `evo1`** (Linux)      | 16c Zen 5 AVX-512 VNNI | T2 / auto (`B=4`)            | `test.wav` (60 s)   | 0.102 s (587×)     | 0.115 s (520×)                     | 0.89×      |
| **Vega 8 `hopper0`** (Linux)       | 8c Zen 2 AVX2          | T3 / auto (`B=1`)            | `test.wav` (60 s)   | 0.829 s (72.3×)    | **0.800 s (75.0×)**                | **1.04×**  |
| **Intel N97 `nucboxg5`** (Win11)   | 4c Alder Lake-N VNNI   | T2 / `--gpu` (`B=1`)         | `test.wav` (60 s)   | 4.158 s (14.4×)    | **3.757 s (16.0×)**                | **1.11×**  |
| **Radeon 880M `vivobook`** (Win11) | 10c Zen 5 AVX-512 VNNI | T2 / declined (1.4× < 1.75×) | `test.wav` (60 s)   | **0.350 s (171×)** | 0.542 s (`--gpu`, 111×)            | auto → CPU |

### Nemotron-3 Diarization (`nemotron-3-diarization.pkf`)

| Board                         | Host CPU               | Tier    | Clip                | CPU Time (×RT) | Vulkan GPU Time (×RT)                       | GPU vs CPU     |
| ----------------------------- | ---------------------- | ------- | ------------------- | -------------- | ------------------------------------------- | -------------- |
| **RTX 5090** (Win11)          | 16c 9950X AVX-512 VNNI | T1 / T2 | `conv2.wav` (60 s)  | 0.107 s (563×) | **0.040 s (1,493×)** / **0.036 s (1,650×)** | **2.68–2.97×** |
| **RTX 5090** (Win11)          | 16c 9950X AVX-512 VNNI | T1 / T2 | `long300` (302.5 s) | 0.560 s (540×) | **0.187 s (1,621×)** / **0.183 s (1,657×)** | **3.00–3.06×** |
| **RTX A4000** (Linux)         | 8c Ryzen 7 5700X AVX2  | T1 / T2 | `conv2.wav` (60 s)  | 0.331 s (181×) | **0.071 s (844×)** / **0.073 s (821×)**     | **4.66×**      |
| **RTX A4000** (Linux)         | 8c Ryzen 7 5700X AVX2  | T2      | `long300` (302.5 s) | 1.832 s (165×) | **0.427 s (708×)**                          | **4.29×**      |
| **DGX Spark GB10** (Linux)    | 10c Grace X925 SVE     | T1 / T2 | `conv2.wav` (60 s)  | 0.137 s (437×) | **0.059 s (1,016–1,025×)**                  | **2.35×**      |
| **Strix Halo `evo1`** (Linux) | 16c Zen 5 AVX-512 VNNI | T2      | `conv2.wav` (60 s)  | 0.082 s (732×) | **0.059 s (1,016×)**                        | **1.39×**      |
| **Vega 8 `hopper0`** (Linux)  | 8c Zen 2 AVX2          | T3      | `conv2.wav` (60 s)  | 0.455 s (132×) | **0.354 s (169×)**                          | **1.29×**      |
