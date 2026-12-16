# Benchmark guide

## Establish a baseline

Use the [development environment](../CONTRIBUTING.md#python) from a Git checkout.
Confirm the imported packages come from that checkout. Record the commit and any diff,
OS, hardware, power mode, dependency versions, checkpoint hashes and prompt split.
Check GPU activity and swap before each block. Treat a noisy run as inconclusive.

The examples assume local Original and Turbo exports in `iris-3b/` and `iris-3b/turbo/`
and a cached Qwen encoder. Use a fresh directory for each process.

```sh
mkdir -p runs
run=$(mktemp -d runs/benchmark.XXXXXXXX)
HF_HUB_OFFLINE=1 python scripts/benchmark.py --checkpoint iris-3b \
  --size 1024x1024 --steps 20 --seed 0 --repeats 3 --profile --out "$run/original.json"
HF_HUB_OFFLINE=1 python scripts/profile_generation.py --checkpoint iris-3b/turbo \
  --seed 0 --repeats 3 --out "$run/turbo"
```

- **Timing.** Alternate baseline and candidate in fresh processes (ABBA, then BAAB).
  Hold seeds, prompts, sizes and weights fixed. Report sample counts, medians, ranges,
  peak process memory and live MPS allocation after unload. Separate first requests,
  repeated prompts and changed prompts. The first repeat includes cold setup.
- **Scope.** Use `scripts/denoise_fixture.py` for saved conditioning and noise.
  This excludes text encoding. Use the real encoder for end-to-end claims.
- **Quality.** Use [the fixed prompts](prompts.json). Compare step velocities against
  FP32 and complete generations across multiple prompts and seeds with
  `scripts/precision_study.py` or `scripts/compare_runs.py`. Check typography
  (`sign-bread`, seed 1), faces and hands. Keep the holdout separate from tuning.

## Historical results

These M5 sessions had different GPU load and swap conditions. Compare variants within
each session. Measure a fresh baseline before making claims about current code.

| Session | Evidence |
| --- | --- |
| v1.0.0 M5 verification (`a910a7d` vs `e20d174`) | Turbo at 1024² in BAAB order (B = v1.0.0). The two B processes recorded four warm repeats (6.69–6.96 s), two changed prompts (7.05–7.37 s) and two cold calls (8.09–8.23 s). Peak physical memory reached 6.45 GiB before changing prompts and 7.46 GiB afterward. One paired 10-step Original run peaked at 7.79 GiB. Zero swapouts and 0 B live MPS allocation after unload. |
| v0.7.0 M5 verification (`3925224`) | Unified `MetalIris` Turbo (`6.96–7.04 s` warm repeat, `8.27 s` changed prompt, `9.62–10.10 s` cold at `1024²`; `6.79 s` warm at `1344 × 768`), `0.73–1.24 s` `preadv` Qwen streaming with prefix KV cache, `1.09 s` Turbo / `2.02 s` Original `dit_load` (`0` swapouts), `0 B` unloaded MPS allocation, and 512² FP32 oracle parity (`relative_l2` 0.0569 at step 0 vs 0.0780 upstream BF16). |
| [v0.6.0 release audit](optimization-2026-10-18.md#independent-release-audit--2026-10-19) | Turbo with real Qwen, Original, CLI startup and exactness checks. Raw audit captures are external. |
| [v0.5.0 release](release-0.5.0.md) | Original and Turbo, including the rejected FP16 candidate and [raw results](results/2026-10-14-release/) |
| [October 11](results/2026-10-11/) | Original pipeline and saved-fixture comparisons below. [Historical commands](results/2026-10-11/commands.sh) predate output overwrite protection. |

The v1.0.0 session (`2026-12-16-v100-cycle2-clean`) used macOS 27.2.1 and Python 3.14.11.
The earlier October sessions used macOS 27.0.1 and Python 3.14.8. The M5 MacBook Pro
(24 GiB, 10-core GPU) ran PyTorch 2.14.1 and Transformers 5.19.0 on AC power.
Cold calls in the v1.0.0 session start at the first pipeline request, after Python imports
and pipeline construction. They include tokenizer setup, text encoding and checkpoint loading.

Pinned checkpoints across sessions: Original `speridlabs/iris-3b` @ `7445443` (SHA-256 `a90e1f4c197bac8491f82078def68884b6a3527ea7fc97a693e3e367372aa80f`), Official Turbo @ `adc05b9` (SHA-256 `7148dbba3117567e34c86fadaae6e10325feb2c0ff3f43fe4938c15c75b356e1`), and `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281e`.

## October 11 Original Baseline (`results/2026-10-11/`)

Measured on commits `c649d8a` / `f4e83f2` with ~40% background GPU utilization logged in `results/2026-10-11/gpu-load.log` (quiet-GPU early runs in `results/2026-10-11/early/` took `39 s` at 10 steps).

### 1. Prompt-to-Image Breakdown (`scripts/benchmark.py`, `1024 × 1024`, CFG 3, DPM-Solver++ 2nd order)

Medians across 3 fresh alternating processes (`[min–max]`):

| Stage (seconds) | 10 Steps | 20 Steps |
| --- | ---: | ---: |
| Python/PyTorch imports | 0.7 [0.7–0.7] | 0.7 [0.7–0.7] |
| Tokenizer & text-encoder setup | 1.4 [1.3–1.6] | 1.4 [1.3–1.4] |
| Streamed Qwen3-VL-4B encoding (pos + neg) | 2.1 [1.9–2.7] | 2.1 [2.0–2.1] |
| DiT load (12 GB FP32 → GPU mixed precision) | 6.1 [5.8–6.1] | 6.1 [5.8–6.2] |
| First image denoising (includes shader compile) | 45.3 [43.0–46.1] | 89.8 [89.7–91.5] |
| **Launch to first image** | **55.5** [54.2–55.8] | **100.2** [99.6–101.9] |
| **Warm request, cached prompt** | **44.9** [43.1–45.3] | **90.5** [90.1–91.3] |
| Warm request, uncached prompt | 48.4 [47.3–48.8] | 94.9 [94.4–95.1] |
| Peak process physical footprint (`proc_pid_rusage`) | 10.0 GiB | 10.0 GiB |

100-step single-process reference: `454 s` first generation, `457.5 s` warm cached, `464.9 s` launch-to-first-image, `10.0 GiB` peak.

### 2. Same-Input Cross-Implementation Denoising (`scripts/denoise_fixture.py`)

Warm denoising only (shared Qwen3-VL states and `default_rng(42)` noise at `1024 × 1024`, two interleaved reverse-order rounds):

| Implementation | Version / Recipe | 10 Steps (s) | 20 Steps (s) | Peak Memory | 10-Step NRMSE / PSNR / LPIPS vs. FP32 |
| --- | --- | ---: | ---: | ---: | --- |
| **Iris-3B Metal** | FP16 trunk, BF16 adapter/PiT, FP32 norms/residual | **42.1** [38.6–45.2] | **92.8** [91.2–94.4] | **10.0 GiB** | 3.50% / 37.9 dB / 0.012 |
| `iris3b-mlx-optimized` (speed) | `b06bbe4` (BF16 MLP, FP32 attention/norms) | 83.6 [83.6–83.9] | 168.9 [167.4–170.4] | 11.4 GiB | 0.64% / 52.7 dB / 0.0006 |
| `iris3b-mlx-optimized` (memory) | `b06bbe4` (`--quantization q8-bf16-fit`) | 84.0 [83.6–84.3] | 168.6 [168.3–168.9] | 10.1 GiB | 0.79% / 50.9 dB / 0.0008 |
| Upstream PyTorch | `a8d1523` (FP32 master under BF16 autocast) | 69.2 [66.4–72.0] | 135.2 [135.1–135.3] | 17.9 GiB | 5.87% / 33.4 dB / 0.032 |

*(Note: Upstream default Mac FP32 required ~20 GiB and swapped heavily on 24 GiB RAM—346 s at 10 steps and 2940 s at 100 steps in an isolated run—so it is not used as a controlled speedup denominator.)*

[Latency](../assets/benchmarks/latency.svg) · [Memory](../assets/benchmarks/memory.svg) · [Startup](../assets/benchmarks/startup.svg)

### Original image quality

Against upstream FP32, eight 512 × 512 generations at 100 steps used the same CPU
noise and saved text states (six development prompts and two holdouts).

| Path | Mean NRMSE | Median NRMSE | Mean LPIPS |
| --- | ---: | ---: | ---: |
| Upstream BF16 autocast | 25.4% | 21.7% | 0.162 |
| Metal FP16 trunk, BF16 adapter and pixel head, FP32 norms and residuals | 8.8% | 5.7% | 0.025 |
| Metal BF16 trunk | 9.2% | 7.7% | 0.030 |

![Separate 1024 × 1024 example with differences from FP32 amplified eightfold](../assets/metal/precision-difference.jpg)

## Rejected and deferred experiments

See also the [v0.6.0 experiments](optimization-2026-10-18.md#rejected-inconclusive-or-deferred).

| Candidate | Reason |
| --- | --- |
| Overlapped Qwen + DiT async loading | Eight reader threads contended for NVMe and virtual memory on M5. Loading took 2.85 s against 1.33 s sequentially and added 0.89 GiB to peak physical memory. |
| [FP16 Turbo](release-0.5.0.md#quality-review) | Faster with better mean LPIPS, but misspelled FRESH BREAD on seed 1. |
| CFG difference reuse or interval (0, 0.95) | Skipped 3–8 unconditional passes and damaged sign text. |
| Reuse of blocks 2–21 | No cache hits at thresholds 0.01, 0.03 or 0.05 over 10 and 20 steps. |
| BF16 GELU lookup | Exact for all 65,536 patterns. Timing differences stayed within noise. |
| Adapter buckets of 64, 128 or 256 tokens | Reduced adapter time from 163 to 38 ms but failed the 1024² velocity check (maximum difference 0.047–0.063). Replaced in v0.7.0 by exact pad-equivariant compaction of trailing zero-state pads to `k + 1` tokens. |
| Asynchronous or windowed mmap DiT loading | Median load time rose from 6.87 to 7.52 s or 6.84 to 7.10 s under unfaulted mmap seeks. Replaced in v0.7.0 by file-offset-sorted `os.preadv` + `F_RDADVISE` with bounded CPU dtype staging (`2.02 s` Original, `1.09 s` Turbo, `0` swapouts). |
| Qwen system-prefix cache (under mmap streaming) | Deferred in v0.6.0 while mmap streaming took 1.37–2.55 s. Enabled in v0.7.0 alongside 1-blit-per-layer `os.preadv` streaming (`0.73–1.24 s`), matching upstream BF16 bitwise. |
| Native RMSNorm | Changed BF16 rounding by up to 0.022. The v0.6.0/v0.7.0 fused kernels preserve FP32 reductions. |
| Single-stream Q+K+V weight packing | Tested in v0.7.0 on M5 (`N=4396, D=2560` BF16): MPS `F.linear` GEMMs were compute-bound (`5.707 ms` split vs `5.714 ms` packed), saving `< 0.01 ms/block` for 230 MB extra weight aliasing. |
| Separable 1D convolutions for wavelet colour fix | Slower on MPS than 2D depthwise blurs; v0.7.0 instead collapses the two pyramids to `content - _low(content - reference)` in FP32 inference (`10.26 → 4.18 ms`). |
