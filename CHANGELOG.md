# Changelog

## [0.7.0](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.7.0) — 2026-12-16

- Unify BF16 Turbo and Original on `MetalIris`, fusing post-norm gated residuals with next-branch
  RMSNorm modulation (`gated_residual_norm_modulate_`), pre-allocated `[text | image]` streams,
  separable 1D pixel positional tables, folded PiT output projections, fused `pixel_mlp_final`
  unpatchifying, and exact pad-equivariant text adapter compaction. Remove duplicate MPS branches
  from `src/iris3b/` (−962 net lines).
- Stream safetensors in file-offset order via `os.preadv` and `F_RDADVISE` with CPU dtype staging
  (eliminating swapouts during 12 GB Original loads), single-blit per-layer Qwen3-VL uploads, and
  a CPU-resident causal prefix KV cache.
- Add `GET /v1/models`, cancellable `POST /v1/models/download` jobs with byte progress and free-space
  checks, `GET /v1/health` size constraints, `iris-metal doctor [--json]`, strict `Host` and
  `Content-Length` parsing, single-pyramid FP32 wavelet colour correction, PNG compression level 3,
  and `O(N)` case-insensitive CLI output reservation.
- Redesign the macOS app around a floating translucent composer with scrubbable capsule chips,
  a progress-ring send/stop button, a free aspect-ratio and megapixel Canvas Studio, proportional
  hover-lift gallery cards, and paused background Metal rendering while generating.
- Add zero-CLI onboarding to the macOS app: automatic discovery of `~/.local/share/iris-engine-*`,
  managed environments, package managers and checkouts; automatic free-port selection and moved-venv
  shebang recovery; a one-click SHA-256-verified engine installer; in-app model readiness and
  downloads; and a privacy-safe setup prompt for AI coding agents in English and Japanese.
- Add 27 seeded property-based invariant and historical-bug regression suites
  (`tests/test_invariants_properties.py`) and enforce CPU fallback kernel offset bounds.

## [0.6.1](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.6.1) — 2026-10-19

- Add 1280 × 720 and 720 × 1280 presets alongside square in the app.
- Ship a matching engine wheel. Inference arithmetic, dependency constraints and API v1 remain unchanged.

## [0.6.0](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.6.0) — 2026-10-19

- Ship the arm64 app, engine wheel and dependency constraints separately.
  The app is ad-hoc signed and unnotarized.
- Fuse Turbo normalization, modulation and residual operations. Reuse text conditioning
  and casts. [Captured outputs matched v0.5.0](benchmarks/optimization-2026-10-18.md).
- Reject non-finite Turbo samples before clamping, bound GPU caches and avoid redundant
  restoration work. Require Pillow 12.3 or later (GHSA-vjc4-5qp5-m44j).
- Add cancellation during loading and encoding, optional long polling and lazy CLI imports.
  Require complete, matched evaluation fixtures and protect existing validation outputs.
- Fix gallery resizing, storage totals, engine restarts, deletion errors and thumbnail handling.

## [0.5.0](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.5.0) — 2026-10-14

- Add [four-step BF16 Turbo](benchmarks/release-0.5.0.md), model capabilities and
  checkpoint provenance in PNGs. Keep a bounded CPU prompt cache across model switches.
- Replace chats with a searchable gallery, projects, a details panel and same-seed regeneration.
  Library format v2 preserves existing images and prevents older apps from dropping Turbo settings.
- Add Japanese and English localization, keyboard navigation, Quick Look and reduced motion.
  Validate Metal kernel parameter lengths. Source release only.

## [0.4.0](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.4.0) — 2026-10-11

- Add manual update checks and engine compatibility checks. Improve cancellation,
  library migration and read-only handling. Validate Metal kernel offsets.
- Source release for the app. The engine stayed at 0.3.0.

## [0.3.0](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.3.0) — 2026-10-11

- First public release of the MPS engine with streamed Qwen encoding, Original generation,
  depth and 4× restoration through the CLI, Python and local HTTP API.
- Add the SwiftUI app with projects, batch generation, comparison and one-time import
  of legacy History. Source release only.
