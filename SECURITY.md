# Security Policy

## Reporting a Vulnerability

Report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/TKY-27/iris-3b-metal/security/advisories/new). Do not open a public issue. Include the affected version or commit, reproduction steps, and security impact.

Fixes are provided on a best-effort basis for `main` and the latest release only.

## Scope

- **`iris-metal serve` (localhost HTTP API):** Designed strictly for unauthenticated loopback (`127.0.0.1`) use. It rejects requests carrying a browser `Origin` header, a `Sec-Fetch-Site` header other than `none`, or non-local `Host` headers to prevent cross-site browser and DNS-rebinding attacks. Bypasses of these checks, denial-of-service crashes, or arbitrary file read/write bugs are in scope. Exposing the server on non-loopback interfaces via `--host` is unsupported.
- **macOS app library handling:** File and metadata handling under `~/Library/Application Support/Iris` and user-supplied input images.
- **Model loading:** The Metal inference engine loads `safetensors` weights only, defaulting to the pinned Hugging Face revisions in `src/iris_metal/cli.py` and `src/iris_metal/text.py`.

## Known Security Boundaries

- Upstream training, resume, sampling, and export scripts under `scripts/` and `src/iris3b/` load `.pth` checkpoints via Python `pickle`; only load `.pth` files you trust.
- Runtime checkpoints downloaded from Hugging Face rely on the integrity of [`speridlabs/iris-3b`](https://huggingface.co/speridlabs/iris-3b) and [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
- Released macOS app archives carry an ad-hoc signature only, without Apple Developer ID signing or notarization; verify `SHA256SUMS` before first-launch approval (see [`docs/macos-updates.md`](./docs/macos-updates.md)).
