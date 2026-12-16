"""Local-first lookup for complete, immutable Hugging Face snapshots."""

import json
import re
import shutil
from pathlib import Path

from huggingface_hub import constants, try_to_load_from_cache

from iris_metal.turbo import TURBO_REVISION, checkpoint_revision

REPO_ID = "speridlabs/iris-3b"
REVISION = "7445443349bc9abe3c96f01ff793e2098ca012b3"
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
QWEN_FILES = ["config.json", "tokenizer*", "vocab.json", "merges.txt", "model*.safetensors*"]
_REQUIRED = {
    "original": ["config.yaml", "model.safetensors"],
    "turbo": ["config.yaml", "distill.yaml", "model.safetensors"],
    "qwen3_vl": ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"],
    **{
        mid: ["config.yaml", "model.safetensors", "empty_prompt.safetensors"] for mid in ("depth", "upscaler")
    },
}


def _spec(title, expected_bytes, repo=REPO_ID, revision=REVISION, folder="", requires=()):
    return dict(
        title=title,
        repo=repo,
        revision=revision,
        expected_bytes=expected_bytes,
        requires=list(requires),
        url=f"https://huggingface.co/{repo}" + (f"/tree/main/{folder}" if folder else ""),
    )


MODEL_SPECS = {
    "qwen3_vl": _spec("Qwen3-VL-4B Text Encoder", 8_875_000_000, QWEN_REPO, QWEN_REVISION),
    "turbo": _spec(
        "Iris-3B Turbo", 5_975_000_000, revision=TURBO_REVISION, folder="turbo", requires=("qwen3_vl",)
    ),
    "original": _spec("Iris-3B Original", 11_950_000_000, requires=("qwen3_vl",)),
    "depth": _spec("Iris-3B Depth", 11_950_000_000, folder="depth"),
    "upscaler": _spec("Iris-3B 4x Upscaler", 11_950_000_000, folder="upscaler"),
}


def download_patterns(mid: str) -> list[str]:
    if mid == "qwen3_vl":
        return QWEN_FILES
    prefix = "" if mid == "original" else f"{mid}/"
    return [prefix + name for name in _REQUIRED[mid]]


def complete_export(root: Path, mid: str) -> bool:
    if not all((root / name).is_file() and (root / name).stat().st_size for name in _REQUIRED[mid]):
        return False
    return mid != "qwen3_vl" or bool(_language_shards(root))


def _language_shards(root: Path) -> set[str]:
    try:
        index = json.loads((root / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        if all(
            isinstance(shard, str)
            and shard == Path(shard).name
            and shard not in ("", ".", "..")
            and "\\" not in shard
            and (root / shard).is_file()
            and (root / shard).stat().st_size
            for shard in shards
        ):
            return shards
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return set()


def cached_snapshot(
    repo: str,
    revision: str | None,
    *,
    language: bool = False,
    turbo: bool = False,
    task: str | None = None,
    inspect_only: bool = False,
) -> Path | None:
    # Branches and tags retain snapshot_download's freshness checks.
    if not inspect_only and (revision is None or re.fullmatch(r"[0-9a-f]{40}", revision) is None):
        return None
    mid = task or ("turbo" if turbo else "qwen3_vl" if language else "original")
    required = _REQUIRED[mid] if language else download_patterns(mid)
    paths = [try_to_load_from_cache(repo, name, revision=revision) for name in required]
    try:
        if not all(
            isinstance(path, str) and Path(path).is_file() and Path(path).stat().st_size for path in paths
        ):
            return None
        root = Path(paths[0]).parent
        # A cache lookup for each file must identify the same snapshot.
        if any(Path(path).parent != root for path in paths[1:]):
            return None
    except OSError:
        return None
    if language and not _language_shards(root):
        return None
    return root


def _export(mid: str, source: str, revision: str | None) -> Path | None:
    root = Path(source)
    if root.is_dir():
        if mid == "turbo" and not (root / "distill.yaml").exists():
            root /= "turbo"
        elif mid == "original" and (root / "distill.yaml").exists():
            return None
        elif mid in ("depth", "upscaler"):
            if (root / mid / "config.yaml").is_file():
                root /= mid
            elif complete_export(root, mid):
                # A standalone task export must not count as both tasks.
                from yaml import YAMLError, safe_load

                try:
                    task = safe_load((root / "config.yaml").read_text())["task"]["name"]
                except (YAMLError, KeyError, TypeError):
                    return None
                if task != ("restoration" if mid == "upscaler" else "depth"):
                    return None
        return root if complete_export(root, mid) else None
    if source == REPO_ID and mid == "turbo":
        local = Path(__file__).resolve().parents[2] / "iris-3b/turbo"
        if checkpoint_revision(local) == revision and complete_export(local, "turbo"):
            return local
    return cached_snapshot(
        source,
        revision,
        language=mid == "qwen3_vl",
        turbo=mid == "turbo",
        task=mid if mid in ("depth", "upscaler") else None,
        inspect_only=True,
    )


def inspect_models(
    checkpoint: str = REPO_ID,
    turbo_checkpoint: str | None = None,
    weights: str = REPO_ID,
    revision: str | None = None,
    turbo_revision: str | None = None,
    weights_revision: str | None = None,
) -> dict:
    """Inspect configured local exports and Hub snapshots without accessing the network."""
    turbo = turbo_checkpoint or (checkpoint if Path(checkpoint).is_dir() else REPO_ID)
    sources = {
        "qwen3_vl": (QWEN_REPO, QWEN_REVISION),
        "turbo": (turbo, turbo_revision),
        "original": (checkpoint, revision),
        "depth": (weights, weights_revision),
        "upscaler": (weights, weights_revision),
    }
    models = []
    installed = set()
    for mid, spec in MODEL_SPECS.items():
        repo, rev = sources[mid]
        if rev is None and repo == REPO_ID:
            rev = spec["revision"]
        size = 0
        try:
            root = _export(mid, repo, rev)
            if root is not None:
                names = set(_REQUIRED[mid])
                if mid == "qwen3_vl":
                    shards = _language_shards(root)
                    if not shards:
                        raise ValueError("missing language shards")
                    names.update(shards)
                files = {(root / name).resolve() for name in names}
                size = sum(path.stat().st_size for path in files)
        except (OSError, ValueError):
            size = 0  # invalid or removed local export
        if size:
            installed.add(mid)
        models.append(
            dict(
                spec,
                id=mid,
                repo=str(repo),
                revision=rev,
                state="installed" if size else "missing",
                installed_bytes=size,
            )
        )
    for model in models:
        model["ready"] = model["id"] in installed and installed.issuperset(model["requires"])
    cache_dir = Path(constants.HF_HUB_CACHE).expanduser().resolve()
    ancestor = next(path for path in (cache_dir, *cache_dir.parents) if path.exists())
    return {"free_bytes": shutil.disk_usage(ancestor).free, "cache_dir": str(cache_dir), "models": models}
