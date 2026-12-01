# Vulkan on the Raspberry Pi 5 (VideoCore VII)

Investigation of whether Vulkan compute on the Raspberry Pi 5 (`phebert@pi16gb`,
BCM2712, VideoCore VII / V3D 7.1.10.2) can accelerate Parakeet TDT 0.6B or
Nemotron 3 Diarization (`nemo-3-diar`), and whether lazy/opportunistic Vulkan
loading is viable in C11. Measured on 2026-11-30 on a fresh `vulkan` branch from
`main` (`9be2903`).

## Short answer

- **No — not worth integrating for the Raspberry Pi 5.** You are not talking
  crazy: VideoCore VII is genuinely Vulkan 1.3 conformant and even has a native
  single-cycle `v8dot` (4x int8 dot-product) hardware instruction, and lazy
  `dlopen("libvulkan.so.1")` loading works cleanly in C11 with zero build-time
  link dependencies (~35 us fallback when absent, ~33 ms init when present).
- **The silicon math is against it on Pi 5:** the Pi 5's four Cortex-A76 cores
  running `neon-dp-a76` are **5.4x to 7.4x faster** than VideoCore VII on int8
  GEMMs (**195–236 GMAC/s** vs **27.6–37.4 GMAC/s**) and **7.5x to 18x faster**
  on float32 attention (**69–74 GFMAC/s** vs **4.0–9.8 GFMAC/s**).
- **GPU-only offload** (the ANE/QNN model) would make Parakeet and
  `nemo-3-diar` roughly **5x–7x slower** and use **more total wall energy**.
- **Heterogeneous CPU+GPU co-execution** runs concurrently with surprisingly low
  contention (-2.4% to -3.1% on CPU, -5% to -10% on GPU, no throttling), but
  Amdahl's law + uncached GPU output readback (`1.59 GB/s`) + lost L2 tile
  fusion caps the realistic end-to-end gain at **~5–9% on Parakeet** (less than
  `--fast` already gives for free on CPU alone: `-10.4%`) and **~4–7% on
  `nemo-3-diar`**, at the cost of a Vulkan runtime/shader stack, +100–624 MB of
  repacked GPU weight memory, and breaking bit-exactness with `backend/ref`
  (V3D 7.1 lacks single-rounding hardware FMA).

## Machine and software measured

| item       | measured on `phebert@pi16gb`                                                                  |
| ---------- | --------------------------------------------------------------------------------------------- |
| board      | Raspberry Pi 5 Model B Rev 1.1, 16 GB LPDDR4X-4267 (17.07 GB/s shared bus), NVMe root         |
| CPU        | 4x Cortex-A76 @ 2400 MHz (`asimddp`, 256 KB L1d, 2 MB L2, 2 MB L3)                            |
| GPU        | VideoCore VII (`V3D 7.1.10.2`), 3 slices, 3 TMUs, 12 QPUs @ 960 MHz (`core` 910 MHz), 0 KB L3 |
| OS / tools | Debian 13 (trixie) arm64, kernel `6.18.60+rpt-rpi-2712`, gcc 14.2.0                           |
| Vulkan     | Mesa `26.2.7-1~bpo13+0~rpt1` (`V3DV`), Vulkan API `1.3.354`, `libvulkan1` `1.4.309`           |

Note on default Pi OS images: `pi16gb` (headless/Lite) had **no Vulkan
runtime or drivers installed** out of the box (`mesa-vulkan-drivers` and
`libvulkan1` had to be installed via `apt`). Installing `mesa-vulkan-drivers`
registers **two** Vulkan devices: `GPU0` (`V3D 7.1.10.2`,
`PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`) and `GPU1` (`llvmpipe`,
`PHYSICAL_DEVICE_TYPE_CPU`). Any opportunistic loader must explicitly reject
`VK_PHYSICAL_DEVICE_TYPE_CPU`.

## V3D 7.1 Vulkan capabilities

From `vulkaninfo` on `V3D 7.1.10.2` (Mesa 26.2.7):

- `subgroupSize = 16` (fixed: `min = max = 16`, `maxComputeWorkGroupInvocations = 256`, `maxComputeSharedMemorySize = 32768`)
- `shaderFloat16 = true`, `shaderInt8 = true`, `shaderInt16 = true`,
  `storageBuffer8BitAccess = true`, `storageBuffer16BitAccess = true`
- `shaderIntegerDotProduct = true` with
  `integerDotProduct4x8BitPackedSignedAccelerated = true` — confirmed via
  `V3D_DEBUG=qpu` to lower `dotPacked4x8EXT` directly to V3D 7.1's native
  1-cycle `v8dot` instruction dual-issued with integer `add`
- **No `VK_KHR_cooperative_matrix`** (no matrix/tensor units)
- **No hardware single-rounding FMA**: `V3D_DEBUG=qpu` confirmed `precise fma()`
  lowers to separate `fmul` + `fadd` (double rounding -> 1 ULP diffs against
  `backend/ref`, max abs error `1.5e-5`–`3.1e-5`, rel `1.8e-7`)
- **Memory**: 1 heap of **4.00 GiB** (32-bit V3D MMU limit even on 16 GB RAM),
  `maxStorageBufferRange = 1 GiB`, 1 memory type:
  `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (**not `HOST_CACHED`**).
  Measured CPU bandwidth to mapped Vulkan memory (32 MB): CPU write `5.04 GB/s`,
  CPU read `1.59 GB/s` (uncached), vs normal RAM memcpy `3.51 GB/s`.

## CPU baselines on `pi16gb` (`neon-dp-a76`, 4 threads)

Best of 5 runs, quiet board (`45°C`, `throttled=0x0`):

| benchmark                                | wall time | throughput / RTF  | notes                                 |
| ---------------------------------------- | --------- | ----------------- | ------------------------------------- |
| Parakeet v2 `test.wav` (60 s, `qb=32`)   | 3.448 s   | 17.4x real time   | +0.031 s VAD; VDD_CORE 5.82 W         |
| Parakeet v2 `test.wav` (60 s, `--fast`)  | 3.089 s   | 19.4x real time   | `qb=64`, -10.4% on CPU alone          |
| Nemotron-3 Diar `conv2.wav` (60 s)       | 1.392 s   | 43.1x real time   | 2 chunks                              |
| Nemotron-3 Diar `conv10m.wav` (600 s)    | 15.682 s  | 38.3x real time   | steady-state `T=684` (spread 0.033 s) |
| `gemmbench` `T=384`, 4 threads (`qb=32`) | 22.52 ms  | 196.7 GMAC/s      | FF-up `4096x1024`: 7.91 ms, 203.5 G   |
| `gemmbench` `T=384`, 4 threads (`qb=64`) | 19.70 ms  | 224.9 GMAC/s      | FF-up `4096x1024`: 6.82 ms, 236.2 G   |
| `pk_k_gemm_f32` (4 threads, Attention)   | —         | 69.3–73.9 GFMAC/s | 139–148 GFLOPS (96% of A76 peak)      |

Stage breakdown (`make PROFILE=1`):

- **Parakeet v2 (`test.wav`, 3.436 s)**: int8 GEMMs **81.2%** (`feed-forward`
  52.8%, `q k v pos` 16.0%, `conv pw1 pw2` 9.1%, `attention out` 3.3%), float32
  `attention` **8.9%**, `subsampling` 4.4%, `glu + depthwise` 2.4%, `quantize`
  1.5%, `decoder` 0.7%, `mel + norms + pos` 0.9%.
- **Nemotron-3 Diar (`conv10m.wav`, 15.692 s)**: int8 linear GEMMs **62.9%**
  (`ff + GELU` 41.8%, `q k v, keys` 15.6%, `attention out` 5.5%), `attention`
  **32.9%** (int8 `Q·K^T` + softmax + float32 `P·V`), rest 4.2%.

## VideoCore VII compute microbenchmarks

### Critical V3D 7.1 quirk: workgroup size controls QPU count

Sweeping `local_size_x` on an unrolled ALU kernel revealed that V3D 7.1's
compute shader dispatcher (CSD) executes one workgroup at a time across the 12
QPUs. Smaller workgroups leave QPUs idle; `local_size = 256` spills into a
second partial wave (12 + 4 subgroups):

| `local_size_x` | subgroups | active QPUs | FP32 GFMAC/s (GFLOPS) | INT8 `v8dot` GMAC/s (GOPS) |
| -------------- | --------- | ----------- | --------------------- | -------------------------- |
| 16             | 1         | 1 / 12      | 3.15 (6.30)           | 11.98 (23.96)              |
| 32             | 2         | 2 / 12      | 6.30 (12.59)          | 23.96 (47.92)              |
| 64             | 4         | 4 / 12      | 11.98 (23.96)         | 45.69 (91.38)              |
| 128            | 8         | 8 / 12      | 23.95 (47.91)         | 91.36 (182.73)             |
| **192**        | **12**    | **12 / 12** | **37.76 (75.53)**     | **143.70 (287.40)**        |
| 256            | 16        | 12 + 4 tail | 25.19 (50.37)         | 95.83 (191.67)             |

At `local_size = 192` (with live `v3d` clock verified at 960 MHz):

- Register-only peak FP32: **37.8 GFMAC/s (75.5 GFLOPS)** (99.9% of instruction-issue ceiling for the loop)
- Register-only peak FP16 (`f16vec2`): **39.3 GFMAC/s (78.6 GFLOPS)**
- Register-only peak INT8 (`v8dot`): **143.7 GMAC/s (287.4 GOPS)**
- GPU DRAM bandwidth (32 MB): **9.97 GB/s** read-only, **9.75 GB/s** copy
- Dispatch latency: **38.5 us** best (43.0 us mean) per submit+fence; **28.5 us/dispatch** for 200 batched dispatches with barriers

### Real GEMM throughput on V3D 7.1 vs Pi 5 CPU

On V3D 7.1, `shared` memory has no dedicated SRAM (reads/writes route through
the TMU), and only 3 TMUs feed all 12 QPUs. Eliminating shared memory/barriers,
using `local_size = (16, 12) = 192`, vectorizing loads (`ivec4`), and swapping
workgroup X/Y for L2T reuse (`cols`-inner) pushed GPU GEMM from 6.1 to 37.4
GMAC/s:

| kernel / shape (`4096x1024, T=384` unless noted)      | GPU time | GPU throughput | CPU (`neon-dp-a76`) | CPU : GPU |
| ----------------------------------------------------- | -------- | -------------- | ------------------- | --------- |
| `PK_Q8` naive `local_size=64` + `shared`              | 262.9 ms | 6.1 GMAC/s     | 7.91 ms (203.5 G)   | 33.2x     |
| `PK_Q8` tuned `ls=192`, `subgroupBroadcast`, zero-cp  | 60.8 ms  | 26.5 GMAC/s    | 7.91 ms (203.5 G)   | 7.7x      |
| `PK_Q8` tuned `ls=192`, `ivec4` A, native `.pkf` W    | 58.3 ms  | 27.6 GMAC/s    | 7.91 ms (203.5 G)   | 7.4x      |
| `PK_Q8` tuned `ls=192`, repacked `ivec4` W, L2T order | 43.0 ms  | 37.4 GMAC/s    | 7.91 ms (203.5 G)   | **5.4x**  |
| Pure int32 ceiling (`qb=K`, zero block-32 dequant)    | 37.7 ms  | 42.8 GMAC/s    | 6.82 ms (236.2 G)   | **5.5x**  |
| Diar FF-up `2048x512 T=684` (`PK_Q8`, `ls=192`)       | 30.9 ms  | 23.2 GMAC/s    | ~3.6 ms (~200 G)    | ~8.6x     |
| FP32 `vec4` GEMM `1024x1024 T=384`                    | 164.8 ms | 9.8 GFMAC/s    | 5.45 ms (73.9 G)    | **7.6x**  |
| FP32 Diar Att `P·V` 1 head `64x688 T=684`             | 7.61 ms  | 4.0 GFMAC/s    | 0.41 ms/h (73.5 G)  | ~18x      |

Why V3D 7.1 ceilings at ~37–43 GMAC/s despite 143.7 GMAC/s register-only ALU:
register-blocked GEMM tiles exceed V3D 7.1's 4-thread register budget (forcing
2-thread occupancy via Mesa's register allocator) and saturate the 3 shared TMUs
and 256 KB L2T / 9.97 GB/s GPU memory path.

## Concurrent CPU + GPU execution and hybrid overhead

Running the fastest GPU kernel (`gemm_q8_both4_2x4_l2`, 37.4 GMAC/s) at 100%
simultaneously with all 4 Cortex-A76 CPU cores:

| workload                     | CPU alone    | CPU + GPU concurrently | GPU concurrent rate | temp / throttled |
| ---------------------------- | ------------ | ---------------------- | ------------------- | ---------------- |
| `gemmbench` `T=384` (4 thr)  | 196.7 GMAC/s | 192.0 GMAC/s (-2.4%)   | 37.3 GMAC/s (-0.2%) | 47.7°C / `0x0`   |
| Parakeet v2 `test.wav` (60s) | 3.448 s      | 3.555 s (+3.1%)        | 33.6 GMAC/s (-10%)  | 68.1°C / `0x0`   |
| Nemotron-3 Diar `conv2.wav`  | 1.392 s      | 1.415 s (+1.7%)        | 35.3 GMAC/s (-5.6%) | — / `0x0`        |

Power (`vcgencmd pmic_read_adc`, `VDD_CORE` rail): idle `0.57 W`, GPU-only
GEMM `1.18 W`, CPU-only Parakeet `5.82 W`.

Measured hybrid split of 15.6% (640 of 4096 rows) of Parakeet's largest GEMM
(`FF-up`, `T=384`) on GPU:

- `copy_in` (aq + ad -> VkMem): `0.035 ms`
- GPU compute (640 rows): `6.447 ms` (~`7.1 ms` under concurrent Parakeet load)
- `copy_out` (983 KB read back from uncached VkMem): `0.629 ms`
- Total GPU slice: `7.11 ms` (effective `35.4 GMAC/s`) vs CPU handling all 4096
  rows in `7.91 ms` (or 3456 rows in `6.88 ms`).

Accounting for Amdahl's law (81.2% int8 GEMM in Parakeet, 62.9% in
`nemo-3-diar`), smaller projections (`1024x1024`, `512x512`), 3.1% CPU
contention, uncached readback, and breaking L2-cached tile fusion (`siluq_tile`,
`geluq_tile`, `pk_panels_tile`):

- **Hybrid per-GEMM split**: realistic net speedup is **~5–9% on Parakeet**
  (less than CPU `--fast`'s `-10.4%`) and **~4–7% on `nemo-3-diar`**.
- **Pipeline split (`nemo-3-diar` on GPU while Parakeet runs on CPU)**:
  `nemo-3-diar` on V3D 7.1 alone would take ~90–100 s for 10 min of audio,
  nearly 2x slower than running **both** Parakeet (34.5 s) and `nemo-3-diar`
  (15.7 s) sequentially on the CPU (50.2 s total).

## Lazy / opportunistic loading feasibility

Verified directly in C11 (`-std=c11 -ldl`, no `-lvulkan` link flag):

- `dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL)` + `dlsym("vkGetInstanceProcAddr")`
- Shaders compiled offline via `glslangValidator` to embedded `uint32_t[]`
  SPIR-V arrays (zero runtime shader compiler dependency)
- Measured fallback when `libvulkan.so.1` is missing: **35 us**
- Measured full init on `pi16gb` (filtering out `llvmpipe`): **32.9 ms**

This loading pattern is clean and directly reusable if `pktito` ever targets
higher-throughput Vulkan GPUs (desktop discrete/integrated GPUs with
`VK_KHR_cooperative_matrix`, or flagship mobile GPUs where GPU >> CPU). It is
simply not justified on Raspberry Pi 5's VideoCore VII.
