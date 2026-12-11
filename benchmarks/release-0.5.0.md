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

## Quality Review & BF16 Remediation

Across the eight-prompt `1024 × 1024` study against an FP32 non-autocast oracle (`scripts/validate_turbo.py`), the mixed-precision Metal FP16 candidate achieved lower mean LPIPS (`0.0325`, PSNR `33.4 dB`) than official BF16 (`0.0785`, PSNR `26.2 dB`) on all 8 prompts, with trunk activations bounded at `956` in / `1936` out. However:

1. **Concrete typography regression:** On storefront seed 1, both FP32 and official BF16 spelled `FRESH BREAD`, whereas the FP16 candidate rendered `FRESH BRIEAD` (FP32 attention nearly doubled denoising time to `13.8–14.0 s` without fixing the spelling).
2. **Release gate decision:** Independent review classified reproducible loss of requested sign text as a blocking Medium defect that lower average LPIPS cannot offset.
3. **Verified remediation:** Production Turbo was restored to the official BF16-autocast forward with BF16 linear storage (reducing live GPU weight allocation from `12.16 GB` to `6.11 GB` vs. FP32 master weights while remaining bitwise identical to the official recipe). Rerunning storefront seed 1 matched the official BF16 pixel digest (`e478e758bba40a7cf8b9cef97c812b576eda82592ab489a8e44d6fdcbd201a20`) and restored `FRESH BREAD` ([`quality-fix.json`](./results/2026-10-14-release/quality-fix.json)). Original seed-0 parity hashes also matched bitwise at 10 steps (`3ce7731df33dcd16b80c92d92deb9c4aaf0a95693c7756f46ee9d214c6a090ef`) and 20 steps (`1b1488cb81cae7fda454830036779b27a5090262db02a508ab8df59b504e1a5e`), with 440 Python tests and 84 Swift tests passing in both English and Japanese locales.

## Reproduction

```bash
HF_HUB_OFFLINE=1 python scripts/profile_generation.py --checkpoint iris-3b/turbo --seed 0 --repeats 2 --out turbo-run
HF_HUB_OFFLINE=1 python scripts/profile_generation.py --checkpoint iris-3b --steps 10 --seed 0 --repeats 3 --out original-10
HF_HUB_OFFLINE=1 python scripts/profile_generation.py --checkpoint iris-3b --steps 20 --seed 0 --repeats 3 --out original-20
python scripts/plot_release_benchmarks.py benchmarks/results/2026-10-14-release
```

For FP32/BF16 numerical comparisons on saved noise and conditioning fixtures, use `scripts/validate_turbo.py` (`prepare`, `fp32`, `reference`, `upstream-bf16`).
