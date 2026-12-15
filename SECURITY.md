# Security policy

Report vulnerabilities through a [private GitHub advisory](https://github.com/TKY-27/iris-3b-metal/security/advisories/new).
Include the version or commit, reproduction steps and impact. Keep sensitive details
out of public issues. Fixes are best effort for `main` and the latest release.

## Local use

- Keep `iris-metal serve` on loopback (default `127.0.0.1:8765`). It has no
  authentication. Other local processes can submit jobs and access results.
  Network exposure is unsupported.
- Treat images and logs as private. Generated PNGs may include prompts and settings.
  The macOS app stores its library in `~/Library/Application Support/Iris`.
- [Verify release checksums](docs/macos-updates.md) before first launch. The v0.6.1
  app has an ad-hoc signature and no Apple notarization.

## Model files

The Metal engine loads safetensors. Its defaults use pinned revisions of
[Iris-3B](https://huggingface.co/speridlabs/iris-3b) and
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
Use trusted sources for custom weights. Upstream training, resume, sampling and
export tools can load pickle-based `.pth` files, which may execute code.
