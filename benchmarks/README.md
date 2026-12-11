# Benchmarks & Optimization Records

This directory holds the reproducible benchmark summaries, raw JSON/log artifacts, evaluation prompt split (`prompts.json`), and historical records of rejected optimization candidates so dead-end experiments are not repeated.

## Benchmark Sessions (Do Not Pool Across Sessions)

Each session below ran under distinct background GPU and system swap conditions on the same M5 MacBook Pro (`Mac17,2`, 10-core CPU/GPU, 24 GiB unified memory, macOS 27.0.1, Python 3.14.8, PyTorch 2.14.1, Transformers 5.19.0, AC power, Low Power Mode off) and must only be compared within its own paired/interleaved blocks:

1. **[v0.6.0 Exactness-First Optimization & Independent Audit (`optimization-2026-10-18.md`)](./optimization-2026-10-18.md):** Fused bit-identical Metal RMSNorm/modulation, PiT BF16 norm-operand, and residual tails for official BF16 Turbo (`12.52 s → 9.81 s` repeated, `18.30 s → 14.05 s` changed prompt with real Qwen text encoding), lazy CLI imports (`654 ms → 77 ms` `--help`), and gallery scroll-gutter layout stabilization.
2. **[v0.5.0 Release Measurements & Quality Gate (`release-0.5.0.md`)](./release-0.5.0.md):** Raw records (`results/2026-10-14-release/`) for Original 10/20-step, official BF16 Turbo (`12.07 s` warm), and the faster mixed-precision FP16 Turbo candidate (`7.63 s` warm) rejected due to a reproducible storefront typography regression (`BREAD` → `BRIEAD`).
3. **v0.3.0 / v0.4.0 Original Baseline (below, `results/2026-10-11/`):** Prompt-to-image timings and same-fixture cross-implementation denoising comparisons against `iris3b-mlx-optimized` and upstream PyTorch BF16 autocast.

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

## Summary of Rejected & Deferred Optimization Candidates

The candidates below were implemented, measured, and rejected so production preserves numerical and visual integrity (additional v0.6.0 micro-experiments are listed in [`optimization-2026-10-18.md`](./optimization-2026-10-18.md#rejected-inconclusive-or-deferred)):

| Candidate | Outcome & Reason for Rejection |
| --- | --- |
| **Mixed-precision FP16 Metal forward for Turbo** | Reduced warm 4-step time (`12.16 s → 7.63 s`) and peak memory (`10.02 → 7.92 GiB`) with closer mean LPIPS to FP32 (`0.0325` vs. `0.0785`), but misspelled `FRESH BREAD` as `FRESH BRIEAD` on storefront seed 1 (FP32 attention doubled time to ~13.9 s without fixing spelling). Restored official BF16 recipe ([details](./release-0.5.0.md#quality-review)). |
| **CFG difference reuse & CFG interval `(0, 0.95)`** | Skipped unconditional branches on 3–8 steps, but caused critical typography regressions on `sign-bread` seed 1 (`BIREAD` extra glyph and duplicate garbled signage). Rejected and removed from runtime. |
| **Middle-block shadow activation reuse (blocks 2–21)** | Fresh-shadow diagnostics across thresholds `.01 / .03 / .05` yielded `0` eligible cache hits at 10 and 20 steps (reconstruction relative error `0.056–0.536`). Removed. |
| **Exact 65,536-entry BF16 GELU lookup table (128 KiB)** | Bitwise-identical across all 65,536 BF16 patterns (including `±0`, subnormals, `±Inf`, `NaN`) and 24 PiT rollout checks, but paired AB/BA medians were neutral/slightly negative (`-0.22 s` at 10 steps, `-0.59 s` at 20 steps) within thermal noise. Reverted. |
| **Fixed 64 / 128 / 256 token adapter buckets** | Cut standalone B2 text-adapter median (`163 ms → 38 ms`), but failed the `rtol=1e-2, atol=1e-2` native `1024²` velocity gate (`max diff 0.047–0.063`). Reverted; full-length adapted conditioning cache retained instead (`192 ms → 0.37 ms` on cache hit). |
| **Asynchronous / byte-windowed DiT tensor loading** | Increased 3-process median load time (`6.87 s → 7.52 s` per-tensor events; `6.84 s → 7.10 s` byte-windowed). Reverted to synchronous CPU→MPS FP32 transfer followed by GPU cast. |
| **Uncached Qwen system-prefix KV cache (~4.65 MiB)** | Deferred: layer compute totals only `0.16–0.19 s` per uncached prompt while weight streaming/transfer accounts for `1.37–2.55 s`. Single-layer nonblocking MPS streaming and local immutable Hub snapshot resolution (`0.98 ms → 0.29 ms`) were retained. |
| **Native `F.rms_norm` replacement** | Faster on isolated shapes, but altered BF16 rounding (max abs diff up to `0.022`). Rejected at the numerical gate; v0.6.0 instead fuses only the elementwise tail while keeping PyTorch's exact `rsqrt(mean(x²) + eps)` reduction. |

## Reproducing Benchmarks

Ensure the GPU is idle (`ioreg -r -d 1 -w 0 -c IOAccelerator | grep "Device Utilization"`) and the system is not swapping before timing:

```bash
pip install -e ".[dev]"
python scripts/benchmark.py --size 1024x1024 --steps 20 --repeats 3 --profile --out run.json
python scripts/denoise_fixture.py fixture.npz --steps 20 --repeats 2
python scripts/denoise_fixture.py fixture.npz --steps 20 --repeats 2 --reference autocast
python scripts/plot_benchmarks.py benchmarks/results/2026-10-11 --assets assets/benchmarks
python scripts/plot_release_benchmarks.py benchmarks/results/2026-10-14-release
```
