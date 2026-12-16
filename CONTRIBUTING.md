# Contributing

For a bug, include the commit or release, Mac model, memory, macOS and Python versions,
a minimal reproduction, and expected and observed behavior. Remove private prompts,
paths and image metadata. [Report security issues privately](SECURITY.md).

## Python

From the repository root, use Python 3.11 or later. CI runs the engine suite on 3.11
and the full suite on 3.14.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_metal_*.py tests/test_compare_runs.py tests/test_invariants_properties.py
```

For the full suite, including upstream training tests, install the training dependencies.

```sh
python -m pip install -e ".[train,dev]"
HF_HUB_OFFLINE=1 python -m pytest -q
```

Tests use tiny random models. CI sets `IRIS_SKIP_GPU_TESTS=1` on virtual GPUs.
Leave it unset locally on Apple Silicon to exercise the Metal kernels.

## macOS app

With Xcode 27, open `apps/macos/Iris.xcodeproj`. For manual testing, run
`python apps/macos/fake_engine.py --port 8790` and set the scheme's launch arguments
to `-enginePort 8790 -libraryRoot /tmp/iris-dev`. This keeps test images separate.
The stand-in uses the HTTP server with CPU substitutes for the models.

```sh
cd apps/macos
xcodebuild test -project Iris.xcodeproj -scheme Iris -destination platform=macOS CODE_SIGNING_ALLOWED=NO
xcodebuild build -project Iris.xcodeproj -scheme Iris -configuration Release CODE_SIGNING_ALLOWED=NO
```

See [CI](.github/workflows/ci.yml) for the additional stand-in integration test.
When changing project settings, update `project.yml` and regenerate the checked-in
project with [XcodeGen](https://github.com/yonaskolb/XcodeGen).

## Pull requests

Keep each change focused. Include regression tests for behavior changes and update
the affected docs. Record changes to upstream code in [NOTICE](NOTICE).
For performance work, include [paired measurements and quality checks](benchmarks/README.md).
Leave checkpoints, local runs and generated images out of the diff.

Contributions are licensed under [Apache 2.0](LICENSE).
