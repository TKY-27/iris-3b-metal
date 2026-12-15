# v0.5.0 Release Measurements & Quality Gate — 2026-10-14

v0.5.0 ships the official BF16 Turbo recipe with request-local conditioning reuse and bounded CPU prompt-cache retention across Original/Turbo switches. A faster mixed-precision FP16 Metal candidate failed the independent typography quality gate and is retained below strictly as an unshipped comparison. Do not pool these numbers with the [October 11 Original baseline](./README.md) or the [v0.6.0 audit](./optimization-2026-10-18.md).

All runs used a base Apple M5 MacBook Pro (24 GiB unified memory, macOS 27.0.1, Python 3.14.8, PyTorch 2.14.1, Transformers 5.19.0, AC power, Low Power Mode off), `1024 × 1024`, prompt `A red fox sleeping in fresh snow, golden hour`, seed 0, and local offline checkpoints.

## Timing & Memory (`results/2026-10-14-release/`)

| Model / Path | Model Load | First Request | Warm Request (min–max) | Peak Process Memory |
| --- | ---: | ---: | ---: | ---: |
| Original · 10 steps (CFG 3) | 6.95 s | 48.96 s | **38.38 s** (37.98–39.19) | 10.03 GiB |
| Original · 20 steps (CFG 3) | 6.54 s | 86.86 s | **76.04 s** (75.30–76.54) | 10.02 GiB |
| Turbo · previous BF16 (`d95c179`) · 4 steps | 2.71 s | 18.63 s | **12.16 s** (12.07–12.32) | 10.02 GiB |
| Official Turbo · released BF16 · 4 steps | 2.80 s | 18.66 s | **12.07 s** (12.06–12.08) | 10.03 GiB |
| Rejected Turbo candidate · Metal FP16 · 4 steps | 2.62 s | 13.94 s | **7.63 s** (7.52–7.78) | 7.92 GiB |

![Turbo warm time and peak process memory, with min–max whiskers](../assets/benchmarks/turbo.svg)

- **Boundaries:** Cold requests measure the first `IrisPipeline` call in a fresh process (checkpoint load, streamed Qwen encoding, Metal setup, denoising, RGB conversion, and metadata attachment; Python imports and PNG disk writes excluded). Model load (`load_dit`) is a sub-interval of the cold request. Warm requests repeat the cached prompt in the same process. Each row reports the median of 4 warm requests; every process unloaded to **zero live MPS tensor allocation** (~1.7 MiB driver overhead).
- **Checkpoints:** Original SHA-256 `a90e1f4c197bac8491f82078def68884b6a3527ea7fc97a693e3e367372aa80f` (`7445443`); Official Turbo SHA-256 `7148dbba3117567e34c86fadaae6e10325feb2c0ff3f43fe4938c15c75b356e1` (`adc05b9`, deterministic flow-Euler sigmas `1, 0.938, 0.833, 0.625` from upstream `cee0c13`). Source digests are archived in [`results/2026-10-14-release/`](./results/2026-10-14-release/).

## Quality review

On [eight prompts](results/2026-10-14-release/quality.json) at 1024 × 1024, the FP16
candidate improved mean LPIPS against FP32 from 0.0785 to 0.0325 and PSNR from
26.2 to 33.4 dB. On storefront seed 1 it rendered `FRESH BRIEAD`. FP32 and official
BF16 both rendered `FRESH BREAD`. FP32 attention nearly doubled denoising time
without fixing the spelling.

The release kept official BF16 autocast with BF16 linear storage. This reduced live
GPU weight allocation from 12.16 GB to 6.11 GB versus FP32 master weights.
[Parity checks](results/2026-10-14-release/quality-fix.json) confirmed the official
storefront digest and Original seed 0 at 10 and 20 steps.

## Reproduction

Follow the [baseline instructions](README.md#establish-a-baseline) using the release
checkout and the settings above. Use `scripts/profile_generation.py` for pipeline
measurements and `scripts/validate_turbo.py` for saved-fixture comparisons.
The unshipped FP16 candidate is historical. To regenerate the chart, use an environment with Matplotlib (included in the
`train` extra). Work on a copy because the plotter rewrites `summary.json`.

```sh
mkdir -p runs
run=$(mktemp -d runs/chart.XXXXXXXX)
cp -R benchmarks/results/2026-10-14-release "$run/results"
python scripts/plot_release_benchmarks.py "$run/results" --out "$run/turbo.svg"
```
