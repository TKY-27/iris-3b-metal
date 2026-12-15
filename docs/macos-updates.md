# Iris for macOS

## Install v0.6.1

You need an Apple Silicon Mac, macOS 15 or later and [Python 3.14](https://www.python.org/downloads/macos/).
The app runs a separate Python engine. The release includes neither Python nor
[model weights](../README.md#get-started). Allow space for both downloads and generated images.

### Verify the download

Save these four files from the [v0.6.1 release](https://github.com/TKY-27/iris-3b-metal/releases/tag/v0.6.1)
to Downloads.

- `Iris-0.6.1-1-arm64.zip`
- `iris_3b_metal-0.6.1-py3-none-any.whl`
- `iris-engine-0.6.1-constraints.txt`
- `SHA256SUMS`

In Terminal, run `(cd ~/Downloads && shasum -a 256 -c SHA256SUMS)`.
Continue only if the ZIP, wheel and constraints file all report `OK`.

### Install the engine

Use a new environment at its final location. Change the path below if it already exists.
Installing dependencies requires network access.

```sh
(
  set -e
  engine="$HOME/.local/share/iris-engine-0.6.1"
  if [ -e "$engine" ] || [ -L "$engine" ]; then
    echo "Choose another path. $engine already exists." >&2
    exit 1
  fi
  python3.14 -m venv "$engine"
  "$engine/bin/python" -m pip install \
    -c "$HOME/Downloads/iris-engine-0.6.1-constraints.txt" \
    "$HOME/Downloads/iris_3b_metal-0.6.1-py3-none-any.whl"
  "$engine/bin/iris-metal" --help
  echo "$engine/bin/iris-metal"
)
```

### Open Iris

1. Unzip the archive in Finder and drag **Iris.app** to **Applications**.
2. Open Iris. The app is ad-hoc signed without Developer ID or notarization.
   If macOS blocks the verified app, follow [Apple's first-launch instructions](https://support.apple.com/guide/mac-help/open-an-app-from-an-unknown-developer-mh40616/mac)
   in **System Settings → Privacy & Security**. Leave Gatekeeper enabled.
3. In Iris Settings, set the engine path to the absolute path printed by the last command.
   Generate an image to check the installation. The first request downloads weights.

Use ⌘F to search, ⌘I to inspect an image and ⇧⌘G to toggle the gallery.
The library lives in `~/Library/Application Support/Iris`.

## Update

Automatic checks contact GitHub and can be disabled in Settings. **View Release** opens
the download page. Install the new app and matching engine manually using that release's
filenames. Keep the previous environment until the new one works.

Iris 0.6.1 accepts engines 0.3.x, 0.5.x and 0.6.x with HTTP API v1. Turbo additionally
requires the engine to advertise support.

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
IRIS_RELEASE_VERSION=0.6.1 \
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
