# Working on Iris-3B Metal

- Start with [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks. Run commands
  from the repository root with the project environment active.
- Keep Apple-specific inference in `src/iris_metal/`. The CLI and HTTP server share
  `IrisPipeline`. Preserve API v1, cancellation, PNG metadata and model switching.
- `src/iris3b/` also serves upstream training. Guard inference fast paths and check
  gradients and CPU fallbacks when touching shared code. Record upstream changes in
  `NOTICE`. Preserve `UPSTREAM_README.md` verbatim.
- The SwiftUI client lives in `apps/macos/`. Keep its project and `project.yml`
  synchronized. Use the stand-in engine and an isolated library for development.

## Before optimizing

1. Read the [benchmark guide](benchmarks/README.md), including rejected experiments.
   Measure the current checkout before editing. Record the commit, local changes,
   hardware, dependency versions, weights, prompts, seeds and timing boundaries.
2. Use a new directory under `runs/` for each experiment. Keep historical results,
   prompt splits and reference outputs intact. Avoid downloading weights for unit tests.
3. Preserve Turbo's four-step BF16 recipe and Original's configurable sampler.
   For exact changes compare step outputs, pre-clamp values, pixels and metadata.
   For numerical changes report FP32 comparisons and inspect the images.
4. Run relevant tests on Apple Silicon for GPU changes. Report skipped checks,
   measured ranges and regressions. Keep speed claims scoped to the measured workload.
