# Security policy

Report vulnerabilities through a [private GitHub advisory](https://github.com/TKY-27/iris-3b-metal/security/advisories/new).
Include the version or commit, reproduction steps and impact. Keep sensitive details
out of public issues. Fixes are best effort for `main` and the latest release.

## Local use

- Keep `iris-metal serve` on loopback (default `127.0.0.1:8765`). It has no
  authentication. Other local processes can submit jobs, access results and, on
  engines that offer `POST /v1/unload`, release the loaded model.
  Network exposure is unsupported.
- The macOS app accepts engines 0.3.x, 0.5.x, 0.6.x, 0.7.x and 1.x that report HTTP
  API v1. It passes `IRIS_PARENT_PID` to engines it launches, so engines from 1.0 do
  not outlive the app. The in-app installer verifies release files against
  `SHA256SUMS` and replaces its environment only after the new one passes a check.
- Treat images and logs as private. Generated PNGs may include prompts and settings.
  The macOS app stores its library in `~/Library/Application Support/Iris`.
- [Verify release checksums](docs/macos-updates.md) before first launch. Released
  macOS builds use an ad-hoc signature without Apple notarization.

## Model files

The Metal engine loads safetensors. Its defaults use pinned revisions of
[Iris-3B](https://huggingface.co/speridlabs/iris-3b) and
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
Use trusted sources for custom weights. Upstream training, resume, sampling and
export tools can load pickle-based `.pth` files, which may execute code.
