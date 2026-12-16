# Iris for macOS

## Install v0.7.0

You need an Apple Silicon Mac running macOS 15 or later and Python 3.11 or later
([Python 3.14 recommended](https://www.python.org/downloads/macos/), or [`uv`](https://docs.astral.sh/uv/)).
The app runs a separate Python engine. The release includes neither Python nor
[model weights](../README.md#get-started). Allow space for both downloads and generated images.

### Quick setup in the app

1. Download `Iris-0.7.0-1-arm64.zip` and `SHA256SUMS` from the
   [v0.7.0 release](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.7.0), verify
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

Save these four files from the [v0.7.0 release](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.7.0)
to Downloads.

- `Iris-0.7.0-1-arm64.zip`
- `iris_3b_metal-0.7.0-py3-none-any.whl`
- `iris-engine-0.7.0-constraints.txt`
- `SHA256SUMS`

In Terminal, run `(cd ~/Downloads && shasum -a 256 -c SHA256SUMS)`.
Continue only if the ZIP, wheel and constraints file all report `OK`.

```sh
(
  set -e
  engine="$HOME/.local/share/iris-engine-0.7.0"
  if [ -e "$engine" ] || [ -L "$engine" ]; then
    echo "Choose another path. $engine already exists." >&2
    exit 1
  fi
  python3.14 -m venv "$engine"
  "$engine/bin/python" -m pip install \
    -c "$HOME/Downloads/iris-engine-0.7.0-constraints.txt" \
    "$HOME/Downloads/iris_3b_metal-0.7.0-py3-none-any.whl"
  "$engine/bin/iris-metal" doctor
)
```

Iris discovers `~/.local/share/iris-engine-*` (newest release first) and
`~/Library/Application Support/Iris/Engine` automatically when the custom path in Settings is
left empty.

Use ⌘F to search, ⌘I to inspect an image, ⌘L to focus the prompt, ⇧⌘R to swap canvas orientation
and ⇧⌘G to toggle the gallery. The library lives in `~/Library/Application Support/Iris`.

## Update

Automatic checks contact GitHub and can be disabled in Settings. **View Release** opens
the download page. Keep the previous environment until the new one works.

Iris 0.7.0 accepts engines 0.3.x, 0.5.x, 0.6.x and 0.7.x with HTTP API v1. Turbo and the in-app
model hub require an engine that advertises them.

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
IRIS_RELEASE_VERSION=0.7.0 \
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
