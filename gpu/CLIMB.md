# Vulkan GPU Backend — Engineering Record & Benchmarks

Opportunistic, zero-SDK, zero-hard-dependency Vulkan compute acceleration for
both **Parakeet TDT 0.6B** (`gpu/vk_parakeet.c`) and **Nemotron-3 Diarization**
(`gpu/vk_diar.c`), sitting behind the API-agnostic `gpu/gpu.h` facade (leaving
room for a future zero-runtime-DLL direct CUDA Driver API backend in `gpu/`).

## Design Goals & Constraints

1. **Zero build-time SDK:** `gpu/vk_min.h` declares only the Vulkan 1.2–1.4
   compute subset and extension structs (`VK_KHR_shader_integer_dot_product`,
   `VK_KHR_cooperative_matrix`, `VK_EXT_memory_budget`, `VK_KHR_16bit_storage`,
   `VK_KHR_shader_float16_int8`). All 11 compute shaders live in
   `gpu/shaders/*.comp` and are precompiled to embedded SPIR-V word arrays in
   `gpu/shaders_spv.h` via `gpu/gen_spv.py` (with `--check` verification and
   `glslangValidator` version stamped in the header).
2. **Zero runtime dependency:** `gpu/vk_device.c` lazily opens `libvulkan.so.1`
   (`dlopen`) on Linux or `vulkan-1.dll` (`LoadLibraryA`) on Windows. Systems
   without Vulkan, headless servers, or GPUs that do not beat the host CPU for
   the model being run quietly fall back to CPU `ref`/SIMD.
3. **On by default on Linux & Windows:** `VULKAN ?= 1` on Linux/Windows; `0`
   on macOS (`Darwin`, where SME2 + ANE dominate) and Android cross-builds.
   Override at build time with `VULKAN=0/1`, or at runtime with `--cpu` /
   `--gpu` or `pk_asr_set_gpu` / `pk_diar_set_gpu`; `PKTITO_GPU=0` in the
   environment keeps every model off the GPU whatever those say.
4. **Full introspection:** `pk_gpu_describe(&info)` (safe before loading any
   model) and per-instance `pk_asr_gpu` / `pk_diar_gpu` expose status, API,
   device, driver, tier, measured GMAC/s, and human-readable reason for
   `pktito-c info`, `pktito-c bench`, `pktito-c -v`, `pktito-server`, and
   `pktito-app`'s About dialog.

---

## Compute Tiers & Selection Policy

| Tier       | Shader               | Weight Format                         | VRAM (Parakeet / Diar) | Requirements                                                 |
| ---------- | -------------------- | ------------------------------------- | ---------------------- | ------------------------------------------------------------ |
| **Tier 1** | `gemm_w8a16_t1.comp` | FP16 unpacked `[R][K]`                | ~1,160 MB / ~197 MB    | `VK_KHR_cooperative_matrix` (16×16×16 FP16→FP32) + `float16` |
| **Tier 2** | `gemm_q8_t2.comp`    | Native `.pkf` `PK_Q8` (16-row panels) | ~580 MB / ~98.5 MB     | `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`)      |
| **Tier 3** | `gemm_w8a16_t3.comp` | FP16 transposed `[K][R]` (`f16vec2`)  | ~1,160 MB / ~197 MB    | Vulkan 1.2 + `storageBuffer16BitAccess` + `shaderFloat16`    |

### Tier 1 vs Tier 2 Crossover (`2026-12-01`, updated `2026-12-02`)

At single-chunk `B=1` (`T <= 383`), Parakeet is partly weight-bandwidth-bound
so Tier 2 (`PK_Q8`, 580 MB) narrowly edged Tier 1 (`FP16`, 1.16 GB) on
Blackwell. Once `B <= 4` batching (`T <= 1,500`) shifts Parakeet into the
compute-bound regime, **Tier 1 (`coop_matrix`) wins cleanly on every NVIDIA
GPU** while **Tier 2 (`dot4x8`) wins decisively on AMD RDNA 3.5** (where Tier 1
probes at ~0.53× of Tier 2):

- RTX 5090 (`long300`, `B=4`): Tier 1 **0.148 s (2,040×)** vs Tier 2 0.171 s (1,766×)
- RTX A4000 (`test.wav` / `long300`, `B=4`): Tier 1 **0.119 s (505×) / 0.524 s (577×)** vs Tier 2 0.157 s (383×) / 0.596 s (507×)
- DGX Spark GB10 (`test.wav` / 87 min `long.wav`, `B=4`): Tier 1 **0.103 s (584×) / 8.62 s (605×)** vs Tier 2 0.110 s (546×) / 9.47 s (551×)
- AMD Strix Halo GFX1151 (`test.wav` / `conv2`): Tier 2 **0.115 s (520×) / 0.059 s (1,016×)** vs Tier 1 0.172 s / 0.077 s

`gpu/vk_device.c` picks Tier 1 whenever `g1 >= g2 * 0.85` (separating NVIDIA
Tensor Cores at 1.0–2.5× from AMD RDNA 3.5 at ~0.53× with a wide deadband so
unified clock jitter never flips tiers between runs). If FP16 weights plus
headroom exceed 85% of available memory (`VK_EXT_memory_budget` clamped against
OS `MemAvailable` / `ullAvailPhys` on unified memory), unpinned opens step down
deterministically to compact Tier 2.

### Per-Model Auto-Adoption Thresholds (`2026-12-02`)

Measured with the load-resilient per-thread DRAM-streaming CPU probe (`16 MB`
cycling slices, `CLOCK_THREAD_CPUTIME_ID` on POSIX, monotonic wall clock on
Windows, ~15 ms CPPC boost warmup) and ~20 ms GPU boost warmup:

- **Discrete GPUs (`PK_VK_ADOPT_RATIO_DISCRETE = 1.35`):** dedicated VRAM + TDP;
  adopted for both models (RTX 5090 ~7.9×, RTX A4000 ~13.1×, Win11 RTX Spark N1X ~2.6–2.9×).
- **Verified unified GPUs (`k_unified_devs` in `gpu/vk_device.c`):**
  on unified memory, shared package TDP and overlapping single-GEMM ratios make
  runtime ratio thresholds unreliable across runs (e.g. Strix Halo wins the
  diarizer at **1.39×** and loses Parakeet at **0.87×**, and under 200% CPU
  load its iGPU throttles from 2.0× down to ~1.05×). Verified chips run only
  their 64×64×64 mathematical correctness sanity check (~2 ms, skipping both
  secondary tier probes and the CPU race) so the same machine never flips tiers,
  batch size, or backend under load:
  - **NVIDIA GB10 / N1X:** Tier 1, both models (`diar 2.35–2.87×`; `ASR 1.12–3.23× 1m`, `2.81× 87m`).
  - **AMD Strix Halo (`GFX1151`):** Tier 2, diarizer only (`1.39×`; ASR stays on CPU; verified 30/30 idle + 20/20 under 200% CPU load).
  - **AMD Vega 8 (`RENOIR`):** Tier 3, diarizer only (`1.29×`; ASR stays on CPU).
- **Unlisted unified iGPUs (`PK_VK_ADOPT_RATIO_UNIFIED_DIAR = 1.50`):**
  auto-adopt the diarizer when GPU beats CPU by ≥1.50× (declining Radeon 880M
  at 0.65×, Intel Iris Xe at 0.52–0.84× idle/loaded, Intel N97 at 0.9×) and
  keep Parakeet on CPU (`--gpu` forces Parakeet on any Vulkan GPU).

---

## Shader & Numerical Climb Log

### `2026-12-01` — Initial bring-up, zero-spill attention & `B <= 4` batching

1. **Cross-vendor 0-bit-diff quantization (`exact_div127`):** SPIR-V `FDiv`
   only guarantees 2.5 ULP, causing 1-ULP `amax / 127.0f` disagreements on
   AMD RADV/Adrenalin and Intel ANV/Windows drivers. Replacing `amax / 127.0`
   with integer IEEE-754 mantissa division in `quant_cast.comp`,
   `layernorm.comp`, and `conv_glu_dw.comp` eliminated 100% of scale diffs
   across all 10 Linux + Windows GPUs (0/500,400 diffs exhaustively).
2. **Blackwell FMA contraction fix (`gemm_q8_t2.comp`):** RTX 5090 fused
   `acc * sc + bias` into an FMA (1-ULP diff vs `backend/ref`). Adding
   `precise float v = acc[i][j] * sc;` restored 0 bit-diffs on RTX 5090.
3. **Eliminating register spilling in FlashAttention (`rel_attn.comp`,
   `rope_attn.comp`):** Dynamically-indexed `float o[8]` / `float o[4][8]`
   accumulators caused NVIDIA, AMD RDNA, AMD GCN, and Intel compilers to spill
   accumulators to local memory. Replacing them with explicit `vec4 o0a, o0b,
o1a, o1b` registers cut `rel_attn` time by **3.4×–3.6×**:
   - RTX 5090: `18.8 ms → 7.4 ms` (`test.wav` lifted `686× → 946×`)
   - AMD Strix Halo: `31.3 ms → 9.3 ms`
   - AMD Vega 8: `257 ms → 71 ms`
4. **Register-only `layernorm.comp` (`D <= 1024`):** Holding 4 elements per
   thread in registers shrank shared memory from 17 KB to 1 KB with explicit
   `barrier()`s after reading `s_red[0]`.
5. **Multi-chunk batching (`B <= 4`) + parallel overlapped CPU decoding
   (`core/asr.c`, `gpu/vk_parakeet.c`):** Packing `B <= 4` compatible-length
   chunks into one `vkQueueSubmit` with shared `pos_emb(T3_max)` and per-slot
   length masking in `rel_attn.comp` / `conv_glu_dw.comp`, overlapped with 4
   lightweight CPU decoder workers (`a->gpu_dec[0..3]`):
   - RTX 5090 `test.wav`: `0.063 s (956×) → 0.055 s (1,092×)`
   - RTX 5090 `long300`: `0.261 s (1,161×) → 0.148 s (2,040×)` (Tier 1)
   - DGX Spark GB10 `test.wav`: `0.112 s (B=1) → 0.103 s (584×)`
   - Compact unified iGPUs (`unified && gpu_gmac < 4000`, e.g. Vega 8 840, Iris Xe
     850, N97 145) saturate their 8–24 EUs/CUs at `B=1`, whereas 40–170 SM/CU GPUs
     (RTX A4000 7,859, Strix Halo 10,500, GB10 14,000, RTX 5090 47,828) benefit from
     `B=4`. `gpu_pick_batch` caps length spread at `3×` (`nmin * 3u >= nmax`) as
     simple padding hygiene so short tail chunks aren't padded into $O(T_{\max}^2)$
     attention beside a much longer chunk.

### `2026-12-02` — ARM64 coherency, load-resilient probe & determinism hardening

6. **Missing Vulkan `HOST_READ` barriers on ARM64 unified memory (`vk_device.c`,
   `vk_parakeet.c`, `vk_diar.c`, `tests/vkcheck.c`):** On DGX Spark GB10
   (Grace ARM64 + Blackwell unified `HOST_CACHED | HOST_COHERENT` memory),
   reading mapped GPU output buffers after `vkWaitForFences` without an
   explicit `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT → VK_PIPELINE_STAGE_HOST_BIT`
   (`SHADER_WRITE → HOST_READ`) barrier allowed stale cache lines to leak into
   1–10 frames on ~3/8–4/20 runs of 87-minute `long.wav`, and intermittently
   failed `probe_tier()`'s 64×64×64 sanity readback (flipping tiers or falling
   back to CPU). Adding `pk_vk_barrier_compute_to_host()` and
   `pk_vk_barrier_xfer_to_host()` eliminated both completely: **40/40
   consecutive 87-minute `long.wav` runs (~8,000 GPU chunks)** on GB10 produced
   identical hashes (`20/20` T1 `B=1` + `10/10` T1 `B=4` all
   `e85dd83034660b82e900aa5d157d8c67f3ac0239`; `10/10` T2 all
   `6b1150264f5f7e4c5d7f9eebc6b960e0be4fe060`).
7. **`--cpu` lane propagation (`core/asr.c`):** `lanes_ready()` / `run_lanes()`
   now force `PK_GPU_MODE_OFF` on worker lanes `1..k` so `--cpu` and
   `pk_asr_set_gpu(a, 0)` never open Vulkan on secondary lanes (verified 3/3
   byte-identical to `PKTITO_GPU=0` on GB10 `long.wav` with zero Mesa stderr,
   and 10/10 bit-exact on i9-12900HK v3 / v3 `--fast`).
8. **Load-resilient CPU adoption probe & clock warmup (`gpu/vk_device.c`):**
   Replaced the barrier-bound 4-rep full-pool GEMM (which collapsed from 900 to
   176–234 GMAC/s on i9-12900HK when another `pktito-c` ran, falsely adopting
   Iris Xe at 2.8–3.8×) with per-thread micro-GEMMs cycling across 16 MB of
   weights timed via `CLOCK_THREAD_CPUTIME_ID` (POSIX) / monotonic wall clock
   (Windows) over ≥15 ms for CPPC boost, plus ≥20 ms GPU boost warmup and a
   `0.85×` Tier 1/2 deadband. On i9-12900HK Iris Xe stays declined at `0.37×`
   idle and `0.53–0.63×` under 200% CPU overload (2 competing `pktito-c`
   processes); Strix Halo probes cleanly at `1.9–2.7×` (10/10); GB10 probes
   cleanly at `2.9–3.7×` Tier 1 (15/15).
9. **Memory budget, 128 MiB weight chunks & lazy pipelines (`vk_device.c`,
   `vk_parakeet.c`, `vk_diar.c`):** Added `pk_vk_avail_bytes()` using
   `VK_EXT_memory_budget` clamped against `/proc/meminfo` `MemAvailable` /
   `GlobalMemoryStatusEx` on unified memory, shrank weight buffer chunks from
   512 MiB to 128 MiB, respected explicit `PKTITO_GPU_TIER` pins, kept the
   winning device open on single-GPU systems, and switched to lazy per-model
   pipeline compilation (`pk_vk_ensure_model_pipes`).

---

### `2026-12-02` — one off switch, and the measuring switches under one name

The environment's part, as it stands for 1.0 (`core/env.c`, README
"Environment variables"). Rows above this one use the names of their day:

- `PKTITO_GPU` takes `0` alone, and it wins: every open is refused, whatever
  mode `pk_asr_set_gpu` set, so a program that sets a mode of its own still
  leaves its user a way off a driver that fails. `PKTITO_GPU=1` and the ten
  other spellings are gone: putting a model on the GPU is `--gpu` or
  `pk_asr_set_gpu(a, 2)`, where a failure has somewhere to be reported.
- `PKTITO_VK_CHECK` is `PKTITO_GPU_CHECK=1`, `PKTITO_VK_PROF` is
  `PKTITO_GPU_PROFILE=1`; `PKTITO_GPU_TIER` takes `1`, `2` or `3`.
- A variable that holds anything else is refused by `pk_model_load` with what
  it takes, where before `PKTITO_GPU_DEV=x` or `PKTITO_GPU_TIER=teir1` ran as
  if unset.

`make check-c` on the Mac (no Vulkan), GB10 and the i9-12900HK's Iris Xe
after the change: the same transcripts and hashes as before it, and
`tests/gpucheck` under `PKTITO_GPU=0` finds a transcriber told the GPU
opening nothing.

## Shader Verification (`tests/vkcheck`, 11/11 GPUs)

Every compute shader (including uneven `B=3` batching `T = {37, 19, 7}` for
`conv_glu_dw` and `rel_attn`, NaN/Inf/edge quantization blocks, and `R=16`
diarizer `head_out` GEMM) passed against `backend/ref` on 11 live GPUs:

| GPU                                      | OS / Driver                       | Tiers      | `vkcheck` |
| ---------------------------------------- | --------------------------------- | ---------- | --------- |
| NVIDIA GeForce RTX 5090                  | Win11 / Vulkan 1.4.351 (discrete) | T1, T2, T3 | 80/80 ok  |
| NVIDIA RTX A4000                         | Linux / Vulkan 1.4.312 (discrete) | T1, T2, T3 | 80/80 ok  |
| NVIDIA GB10 (DGX Spark)                  | Linux / Vulkan 1.4.312 (unified)  | T1, T2, T3 | 80/80 ok  |
| NVIDIA RTX Spark N1X (6144-core)         | Win11 ARM64 / Vulkan 1.4.351      | T1, T2, T3 | 80/80 ok  |
| AMD Radeon Graphics (Strix Halo GFX1151) | Linux / Vulkan 1.4.318 (unified)  | T1, T2, T3 | 80/80 ok  |
| AMD Radeon 880M                          | Win11 / Vulkan 1.3.302 (unified)  | T1, T2, T3 | 80/80 ok  |
| AMD Radeon Graphics (Vega 8 RENOIR)      | Linux / Vulkan 1.4.335 (unified)  | T3         | 64/64 ok  |
| Intel Iris Xe Graphics (ADL GT2)         | Linux / Vulkan 1.4.335 (unified)  | T2, T3     | 72/72 ok  |
| Intel Iris Xe Graphics                   | Win11 / Vulkan 1.4.323 (unified)  | T2, T3     | 72/72 ok  |
| Intel UHD (Core 3 304)                   | Win11 / Vulkan 1.4.356 (unified)  | T2, T3     | 72/72 ok  |
| Intel UHD Graphics (N97)                 | Win11 / Vulkan 1.3.224 (unified)  | T2, T3     | 72/72 ok  |

---

## Accuracy Verification

### Parakeet TDT 0.6B (`v2`) — Paired `dlogp` & Encoder Error vs Float32 NeMo (`ls200`, `2026-12-02`)

Live encoder outputs from `libpktito` (CPU `ref` and Vulkan Tiers 1–3 on AMD
Strix Halo) scored through `tools/quantcheck.py`'s `path_logp` and float32
reference decoder over all 200 LibriSpeech recordings (26.5 min, 4,226 words),
mirroring `tools/ane/anecheck.py`:

| Encoder Path                  | WER   | Errors / Words | Changed vs f32 | Paired `dlogp` | `t`  | `enc err` |
| ----------------------------- | ----- | -------------- | -------------- | -------------- | ---- | --------- |
| NeMo `f32` (reference)        | 1.51% | 64 / 4,226     | —              | —              | —    | —         |
| CPU `ref` (int8 `qb=32`)      | 1.49% | 63 / 4,226     | 2 / 200        | -0.01204       | -2.1 | 0.0366    |
| Vulkan **T1** (`coop_matrix`) | 1.51% | 64 / 4,226     | 4 / 200        | -0.02161       | -2.5 | 0.0308    |
| Vulkan **T2** (`dot4x8` q8)   | 1.49% | 63 / 4,226     | 2 / 200        | -0.01428       | -2.4 | 0.0372    |
| Vulkan **T3** (`f16vec2`)     | 1.49% | 63 / 4,226     | 5 / 200        | -0.02112       | -2.6 | 0.0308    |

### Parakeet TDT 0.6B — Full 560-Recording Corpus WER (RTX 5090, `2026-12-01`)

| Corpus                               | Backend / Tier                    | WER   | Errors / Words | Differ vs NeMo f32 | WER vs NeMo f32 |
| ------------------------------------ | --------------------------------- | ----- | -------------- | ------------------ | --------------- |
| **LibriSpeech 200** (`v2`, 26.5 min) | CPU `ref` (bit-exact)             | 1.51% | 64 / 4,226     | 4 / 200            | 0.07%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T1** (`coop_matrix` f16) | 1.49% | 63 / 4,226     | 5 / 200            | 0.05%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T2** (`dot4x8` q8)       | 1.49% | 63 / 4,226     | 4 / 200            | 0.05%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T3** (`f16vec2`)         | 1.49% | 63 / 4,226     | 4 / 200            | 0.05%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | CPU `ref` (bit-exact)             | 4.42% | 338 / 7,649    | 45 / 360           | 0.35%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T1** (`coop_matrix` f16) | 4.45% | 340 / 7,649    | 46 / 360           | 0.42%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T2** (`dot4x8` q8)       | 4.37% | 334 / 7,649    | 44 / 360           | 0.45%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T3** (`f16vec2`)         | 4.43% | 339 / 7,649    | 42 / 360           | 0.39%           |

Encoder cosine similarity vs CPU `ref` on `test.wav`: mean `0.99988–0.99990`, 0 NaNs across all 3 tiers.

### Nemotron-3 Diarization — Parity on `tests/data/conv2.wav` (60 s, 92,032 probs, `2026-12-01`)

- **Probability MAE vs CPU `ref`:** `0.00002` (Tier 2), `0.00003` (Tiers 1 & 3), 0 NaNs.
- **Decision flips (`p > 0.5`):** `0–3 / 92,032` (`0.00%–0.01%`).
- **Speaker turn diff vs `tests/data/conv2.speakers.txt`:** **0.000 s diff** (byte-for-byte identical) on RTX 5090 (T1, T2, T3), DGX Spark GB10 (T2), and Vega 8 (T3); 10 ms edge on one turn on Strix Halo (T2) and Intel Iris Xe (T2).
- **`tests/holdcheck` (9 streaming / held runs):** passed 9/9 on RTX 5090, RTX A4000, GB10, Strix Halo, Vega 8, and Iris Xe.

---

## End-to-End Speed Benchmarks (`2026-12-01` / `2026-12-02`)

### Parakeet TDT 0.6B (`parakeet-tdt-0.6b-v2`, Best of 5 unless noted)

| Board                           | Host CPU               | Tier / Auto Policy          | Clip                | CPU Time (×RT)     | Vulkan GPU Time (×RT)              | GPU vs CPU             |
| ------------------------------- | ---------------------- | --------------------------- | ------------------- | ------------------ | ---------------------------------- | ---------------------- |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.131 s (457×)     | **0.055 s (1,092×)** (T2: 0.054 s) | **2.38×**              |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)           | `long300` (302.5 s) | 0.301 s (1,004×)   | **0.148 s (2,040×)** (T2: 0.171 s) | **2.03×**              |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.541 s (111×)     | **0.119 s (505×)** (T2: 0.157 s)   | **4.55×**              |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)           | `long300` (302.5 s) | 0.739 s (409×)     | **0.524 s (577×)** (T2: 0.596 s)   | **1.41×**              |
| **DGX Spark GB10** (Linux)      | 20c Grace SVE+I8MM     | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.115 s (520×)     | **0.103 s (584×)** (T2: 0.110 s)   | **1.12×**              |
| **DGX Spark GB10** (Linux)      | 20c Grace SVE+I8MM     | T1 / auto (`B=4`, cold CLI) | `long.wav` (87 min) | 24.2 s (215×)      | **8.62 s (605×)** (T2: 9.47 s)     | **2.81×**              |
| **RTX Spark N1X** (Win11 ARM64) | 20c Grace SVE+I8MM     | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.333 s (180×)     | **0.103 s (585×)**                 | **3.23×**              |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto → CPU (ASR)       | `test.wav` (60 s)   | **0.102 s (587×)** | 0.115 s (`--gpu`, 520×)            | 0.89× (declined → CPU) |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto → CPU (ASR)       | `test5m` (300 s)    | **0.442 s (679×)** | 0.507 s (`--gpu`, 592×)            | 0.87× (declined → CPU) |
| **Vega 8** (Linux)              | 8c Zen 2 AVX2          | T3 / auto → CPU (ASR)       | `test.wav` (60 s)   | 0.829 s (72.3×)    | 0.800 s (`--gpu`, 75.0×)           | 1.04× (declined → CPU) |
| **Intel N97** (Win11)           | 4c Alder Lake-N VNNI   | T2 / auto → CPU             | `test.wav` (60 s)   | 4.158 s (14.4×)    | 3.757 s (`--gpu`, 16.0×)           | 1.11× (declined → CPU) |
| **Radeon 880M** (Win11)         | 10c Zen 5 AVX-512 VNNI | T2 / auto → CPU             | `test.wav` (60 s)   | **0.350 s (171×)** | 0.542 s (`--gpu`, 111×)            | 0.65× (declined → CPU) |
| **Iris Xe** (Linux)             | 14c i9-12900HK VNNI    | T2 / auto → CPU             | `test.wav` (60 s)   | **0.25 s (240×)**  | slower (`--gpu`)                   | 0.37× probe → CPU      |

### Nemotron-3 Diarization (`nemotron-3-diarization.pkf`, Best of 5)

| Board                           | Host CPU               | Tier / Auto Policy | Clip                | CPU Time (×RT) | Vulkan GPU Time (×RT)                       | GPU vs CPU     |
| ------------------------------- | ---------------------- | ------------------ | ------------------- | -------------- | ------------------------------------------- | -------------- |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.107 s (563×) | **0.040 s (1,493×)** / **0.036 s (1,650×)** | **2.68–2.97×** |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / T2 / auto     | `long300` (302.5 s) | 0.560 s (540×) | **0.187 s (1,621×)** / **0.183 s (1,657×)** | **3.00–3.06×** |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.331 s (181×) | **0.071 s (844×)** / **0.073 s (821×)**     | **4.66×**      |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T2 / auto          | `long300` (302.5 s) | 1.832 s (165×) | **0.427 s (708×)**                          | **4.29×**      |
| **DGX Spark GB10** (Linux)      | 20c Grace X925 SVE     | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.137 s (437×) | **0.059 s (1,016–1,025×)**                  | **2.35×**      |
| **RTX Spark N1X** (Win11 ARM64) | 20c Grace SVE+I8MM     | T1 / auto          | `conv2.wav` (60 s)  | 0.175 s (342×) | **0.061 s (977×)**                          | **2.87×**      |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto          | `conv2.wav` (60 s)  | 0.082 s (732×) | **0.059 s (1,016×)**                        | **1.39×**      |
| **Vega 8** (Linux)              | 8c Zen 2 AVX2          | T3 / auto          | `conv2.wav` (60 s)  | 0.455 s (132×) | **0.354 s (169×)**                          | **1.29×**      |
