# Iris for macOS

## Install v1.0.0

You need an Apple Silicon Mac running macOS 15 or later and Python 3.11–3.14
([Python 3.14 recommended](https://www.python.org/downloads/macos/), or [`uv`](https://docs.astral.sh/uv/)).
The app runs a separate Python engine. The release includes neither Python nor
[model weights](../README.md#get-started). Allow space for both downloads and generated images.

### Quick setup in the app

1. Download `Iris-1.0.0-1-arm64.zip` and `SHA256SUMS` from the
   [v1.0.0 release](https://github.com/TKY-27/iris-3b-metal/releases/tag/v1.0.0), verify
   `shasum -a 256 --ignore-missing -c SHA256SUMS` in `~/Downloads`, unzip **Iris.app**, and move
   it to **Applications**.
2. Open Iris. The app is ad-hoc signed without Developer ID or notarization.
   If macOS blocks the verified app, follow [Apple's first-launch instructions](https://support.apple.com/guide/mac-help/open-an-app-from-an-unknown-developer-mh40616/mac)
   in **System Settings → Privacy & Security**. Leave Gatekeeper enabled.
3. Click **Install Engine Automatically** on the setup card (creates a private environment in
   `~/Library/Application Support/Iris/Engine` and verifies the release wheel and constraints against
   `SHA256SUMS`), or click **Copy Setup Prompt for AI Agent** to paste a ready-made setup request
   into Codex or Claude Code. Model weights can then be downloaded directly inside the app.

### Manual verification and engine setup

Save these four files from the [v1.0.0 release](https://github.com/TKY-27/iris-3b-metal/releases/tag/v1.0.0)
to Downloads.

- `Iris-1.0.0-1-arm64.zip`
- `iris_3b_metal-1.0.0-py3-none-any.whl`
- `iris-engine-1.0.0-constraints.txt`
- `SHA256SUMS`

In Terminal, run `(cd ~/Downloads && shasum -a 256 -c SHA256SUMS)`.
Continue only if the ZIP, wheel and constraints file all report `OK`.

```sh
(
  set -e
  engine="$HOME/.local/share/iris-engine-1.0.0"
  if [ -e "$engine" ] || [ -L "$engine" ]; then
    echo "Choose another path. $engine already exists." >&2
    exit 1
  fi
  python3.14 -m venv "$engine"
  "$engine/bin/python" -m pip install \
    -c "$HOME/Downloads/iris-engine-1.0.0-constraints.txt" \
    "$HOME/Downloads/iris_3b_metal-1.0.0-py3-none-any.whl"
  "$engine/bin/iris-metal" doctor
)
```

Iris discovers `~/.local/share/iris-engine-*` (newest release first) and
`~/Library/Application Support/Iris/Engine` automatically when the custom path in Settings is
left empty. Choosing an engine in Settings, or applying a new path, launches that engine even
when another engine already answers on the port; Iris then uses a free loopback port.

The in-app installer builds the new environment beside the current one
(`Engine.installing`) and replaces the current one only after the new engine passes its check.
The replaced environment goes to the Trash. A failed or cancelled install leaves the current
engine as it was; if the moved engine fails its final check, Iris puts the previous one back.
The installer prefers Python 3.11–3.14 because new Python releases often lack PyTorch wheels.

## Settings and controls

The Settings button at the bottom left of the window, or ⌘,, opens every setting in one panel:

- **Generation**: model, canvas size, steps, guidance, seed and negative prompt.
- **Image Processing**: depth resolution (`max_side` 512–2048) and, for Restore and Upscale,
  wavelet color correction (`color_fix`) and the automatic size budget (`budget`). Without
  the budget, the engine accepts inputs of at most 512 × 1024 pixels.
- **Engine & Memory**: status, version, port, the resident model, **Release GPU Memory** and an
  idle timer (5, 15 or 30 minutes). Engines that report `supports_unload` unload the model with
  `POST /v1/unload`. With older engines, Iris stops an engine it launched and starts it again
  with the next request; it leaves an engine started elsewhere running.
- **Models & Library**: downloads, the model files in Finder, free disk space and the library.
- **General**: appearance, the pointer-reactive background and updates.

Esc, a click outside the panel or its close button dismisses it.

Use ⌘F to search, ⌘I to show or hide details, ⌘L to focus the prompt, ⌘↩ to generate, ⌘. to stop,
⇧⌘R to swap canvas orientation and ⇧⌘G to toggle the gallery. The library lives in
`~/Library/Application Support/Iris`.

## Update

Automatic checks contact GitHub and can be disabled in Settings. **View Release** opens
the download page. Keep the previous environment until the new one works.

Iris accepts engines 0.3.x, 0.5.x, 0.6.x, 0.7.x and 1.x with HTTP API v1, including
pre-releases such as `1.0.0rc1`. A source checkout that reports `0+unknown` is accepted when it
reports API v1. Turbo, the in-app model hub and memory release require an engine that
advertises them.

Iris passes `IRIS_PARENT_PID` to an engine it launches. Engines from 1.0 exit when Iris is
gone, even after a crash or Force Quit; earlier engines ignore the variable.

## Build from source

From the repository root with Xcode 27 and the [engine installed](../README.md#get-started),
run the following commands and select your virtual environment's `bin/iris-metal` in Settings.

```sh
xcodebuild -project apps/macos/Iris.xcodeproj -scheme Iris -configuration Release \
  -derivedDataPath apps/macos/build CODE_SIGNING_ALLOWED=NO build
codesign --force --sign - apps/macos/build/Build/Products/Release/Iris.app
```

## Maintainer packaging

Validate the packaging arguments without creating files.

```sh
IRIS_RELEASE_VERSION=1.0.0 \
IRIS_RELEASE_BUILD=1 \
IRIS_RELEASE_OUTPUT=/absolute/path/to/new-output \
  apps/macos/package_release.sh --mode ad-hoc --dry-run
```

With `--execute`, the script creates an arm64 app ZIP in a new output directory.
Developer ID packaging is a separate mode. Build the matching wheel, collect the
constraints and generate checksums separately. The script does not publish releases.

Include this compatibility marker in stable release notes for app update checks.

```html
<!-- iris-macos: {"minimumSystemVersion":"15.0","architectures":["arm64"]} -->
```
