import threading
import weakref

import pytest
import torch
from safetensors.torch import save_file

from iris_metal import cache, loading
from test_metal_engine import _randomized_model, requires_mps
from test_metal_pipeline import _pipeline


@pytest.mark.parametrize(
    "partial", [None, "config.json", "tokenizer.json", "model.safetensors.index.json", "shard.safetensors"]
)
def test_complete_and_partial_language_cache(tmp_path, monkeypatch, partial):
    files = {
        "config.json": "{}",
        "tokenizer.json": "{}",
        "tokenizer_config.json": "{}",
        "model.safetensors.index.json": '{"weight_map":{"model.language_model.x":"shard.safetensors"}}',
        "shard.safetensors": "fixture",
    }
    for name, data in files.items():
        if name != partial:
            (tmp_path / name).write_text(data)
    monkeypatch.setattr(
        cache,
        "try_to_load_from_cache",
        lambda repo, name, revision: str(tmp_path / name) if (tmp_path / name).exists() else None,
    )
    actual = cache.cached_snapshot("repo", "a" * 40, language=True)
    assert actual == (tmp_path if partial is None else None)


def test_mutable_revision_does_not_use_local_shortcut(monkeypatch):
    monkeypatch.setattr(
        cache, "try_to_load_from_cache", lambda *a, **k: pytest.fail("mutable revision must use hub")
    )
    assert cache.cached_snapshot("repo", "main") is None
    assert cache.cached_snapshot("repo", None) is None


@pytest.mark.parametrize("index", ['{"weight_map":[]}', '{"weight_map":{}}', "invalid"])
def test_invalid_language_index_falls_back(tmp_path, monkeypatch, index):
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        (tmp_path / name).write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(index)
    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda repo, name, revision: str(tmp_path / name))
    assert cache.cached_snapshot("repo", "a" * 40, language=True) is None


def test_cache_rejects_mixed_snapshots_and_shard_traversal(tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for root in (first, second):
        (root / "config.json").write_text("{}")
        (root / "tokenizer.json").write_text("{}")
        (root / "tokenizer_config.json").write_text("{}")
        (root / "model.safetensors.index.json").write_text(
            '{"weight_map":{"model.language_model.x":"shard.safetensors"}}'
        )
        (root / "shard.safetensors").write_text("fixture")
    monkeypatch.setattr(
        cache,
        "try_to_load_from_cache",
        lambda repo, name, revision: str((second if name == "tokenizer.json" else first) / name),
    )
    assert cache.cached_snapshot("repo", "a" * 40, language=True) is None
    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda repo, name, revision: str(first / name))
    (first / "model.safetensors.index.json").write_text(
        '{"weight_map":{"model.language_model.x":"../second/shard.safetensors"}}'
    )
    assert cache.cached_snapshot("repo", "a" * 40, language=True) is None


def test_checkpoint_cache_and_existing_directory(tmp_path, monkeypatch):
    from iris_metal.cli import resolve_checkpoint

    (tmp_path / "config.yaml").write_text("model: {}")
    (tmp_path / "model.safetensors").write_text("fixture")
    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda repo, name, revision: str(tmp_path / name))
    assert cache.cached_snapshot("repo", "a" * 40) == tmp_path
    (tmp_path / "model.safetensors").unlink()
    assert cache.cached_snapshot("repo", "a" * 40) is None
    assert resolve_checkpoint(str(tmp_path), None) == tmp_path


class AdaptEngine:
    dtype = text_dtype = attention_dtype = torch.float32

    def __init__(self):
        self.dit = object()
        self.calls = []

    def encode_text(self, states, mask):
        self.calls.append(states.clone())
        return states + 2


def test_adapted_cache_order_duplicates_versions_and_unload(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path, monkeypatch)
    engine = AdaptEngine()
    pipe._engine = engine
    texts = ["aa", "b", "aa", ""]
    raw = pipe.encode(texts)
    first = pipe._conditioning(texts, raw, engine)
    assert first.flatten().tolist() == [4, 3, 4, 2]
    assert len(engine.calls) == 1 and len(engine.calls[0]) == 4
    assert torch.equal(pipe._conditioning(texts, raw, engine), first)
    assert len(engine.calls) == 1
    first.add_(100)
    assert pipe._conditioning(texts, raw, engine).flatten().tolist() == [4, 3, 4, 2]
    assert len(engine.calls) == 1
    raw[0][0].add_(1)
    assert pipe._conditioning(texts, raw, engine).flatten().tolist() == [5, 3, 5, 2]
    assert len(engine.calls) == 2
    engine.text_dtype = torch.bfloat16
    pipe._conditioning(texts, raw, engine)
    assert len(engine.calls) == 3
    other = AdaptEngine()
    pipe._conditioning(texts, raw, other)
    assert len(other.calls) == 1
    pipe.unload()
    assert not pipe._adapted and pipe._conditioning_identity is None


def test_adapted_cache_invalidates_after_adapter_or_position_mutation(tmp_path, monkeypatch):
    class MutableEngine(AdaptEngine):
        def __init__(self):
            super().__init__()
            self.dit = torch.nn.Module()
            self.dit.y_embedder = torch.nn.Linear(1, 1, bias=False)
            self.dit.y_pos_embedding = torch.nn.Parameter(torch.zeros(1, 1))

        def encode_text(self, states, mask):
            self.calls.append(states.clone())
            return self.dit.y_embedder(states) + self.dit.y_pos_embedding

    pipe = _pipeline(tmp_path, monkeypatch)
    engine = MutableEngine()
    raw = pipe.encode(["a"])
    first = pipe._conditioning(["a"], raw, engine)
    assert len(engine.calls) == 1
    assert torch.equal(pipe._conditioning(["a"], raw, engine), first)
    assert len(engine.calls) == 1
    with torch.no_grad():
        engine.dit.y_embedder.weight.add_(1)
    second = pipe._conditioning(["a"], raw, engine)
    assert len(engine.calls) == 2
    assert not torch.equal(second, first)
    with torch.no_grad():
        engine.dit.y_pos_embedding.add_(1)
    third = pipe._conditioning(["a"], raw, engine)
    assert len(engine.calls) == 3
    assert not torch.equal(third, second)


def test_combined_cache_budget_and_large_batch(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path, monkeypatch, cache_size=2)
    engine = AdaptEngine()
    for texts in [["a", ""], ["bb", ""], ["ccc", ""], ["a", "bb", "ccc", ""]]:
        raw = pipe.encode(texts)
        result = pipe._conditioning(texts, raw, engine)
        assert result.flatten().tolist() == [len(t) + 2 for t in texts]
        used = sum(pipe._encoding_bytes(e) for e in pipe._encodings.values()) + sum(
            pipe._encoding_bytes((e[1],)) for e in pipe._adapted.values()
        )
        assert used <= pipe._cache_budget


def test_inference_mode_inputs_preserve_public_api(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path, monkeypatch)
    engine = AdaptEngine()
    with torch.inference_mode():
        raw = pipe.encode(["a", ""])
        result = pipe._conditioning(["a", ""], raw, engine)
    assert result.flatten().tolist() == [3, 2]
    assert not pipe._adapted


def test_adapted_cache_keeps_recent_prompts_and_recurring_negative(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path, monkeypatch, cache_size=64)
    engine = AdaptEngine()
    for text in ["a", "b", "c", "d", "e"]:
        raw = pipe.encode([text, ""])
        pipe._conditioning([text], raw[:1], engine)
        pipe._conditioning([""], raw[-1:], engine)
    assert list(pipe._adapted) == [("c",), ("d",), ("e",), ("",)]


def test_cache_preserves_batch_dependent_arithmetic(tmp_path, monkeypatch):
    class BatchSensitiveEngine(AdaptEngine):
        def encode_text(self, states, mask):
            self.calls.append(states.clone())
            return states + 100 * len(states) + torch.arange(len(states))[:, None]

    pipe = _pipeline(tmp_path, monkeypatch, cache_size=64)
    engine = BatchSensitiveEngine()
    for texts in [["a"], ["a", "bb", "a"], ["bb", "a", "a"]]:
        raw = pipe.encode(texts)
        result = pipe._conditioning(texts, raw, engine)
        expected = [len(text) + 100 * len(texts) + i for i, text in enumerate(texts)]
        assert result.flatten().tolist() == expected
        calls = len(engine.calls)
        assert torch.equal(pipe._conditioning(texts, raw, engine), result)
        assert len(engine.calls) == calls


def test_partial_checkpoint_snapshot_uses_existing_download_fallback(tmp_path, monkeypatch):
    import huggingface_hub

    from iris_metal.cli import REPO_ID, REVISION, resolve_checkpoint

    (tmp_path / "config.yaml").write_text("model: {}")
    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda repo, name, revision: str(tmp_path / name))
    calls = []

    def download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert resolve_checkpoint(REPO_ID, None) == tmp_path
    assert calls == [
        (REPO_ID, {"revision": REVISION, "allow_patterns": ["config.yaml", "model.safetensors"]})
    ]


def test_task_exports_resolve_from_a_complete_immutable_cache(tmp_path, monkeypatch):
    import huggingface_hub

    from iris_metal.tasks import resolve_task

    folder = tmp_path / "snapshot/upscaler"
    folder.mkdir(parents=True)
    for name in ("config.yaml", "model.safetensors", "empty_prompt.safetensors"):
        (folder / name).write_text("fixture")
    monkeypatch.setattr(
        cache, "try_to_load_from_cache", lambda repo, name, revision: str(tmp_path / "snapshot" / name)
    )
    downloads = []
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: downloads.append(k) or str(tmp_path / "hub")
    )
    assert resolve_task("org/repo", "restoration", "a" * 40) == folder
    assert downloads == []
    assert resolve_task("org/repo", "restoration", "main") == tmp_path / "hub/upscaler"  # mutable
    (folder / "empty_prompt.safetensors").write_text("")  # partial download
    assert resolve_task("org/repo", "restoration", "a" * 40) == tmp_path / "hub/upscaler"
    assert [k["allow_patterns"] for k in downloads] == [["upscaler/*"], ["upscaler/*"]]
    assert resolve_task(str(tmp_path / "snapshot"), "restoration", None) == folder  # local export


@requires_mps
def test_mixed_weights_reach_mps_in_final_precision_and_match_device_casts(tmp_path, monkeypatch):
    source = _randomized_model()
    weights = source.state_dict()
    path = tmp_path / "model.safetensors"
    save_file({name: t.contiguous() for name, t in weights.items()}, path)
    target = source.to_empty(device="meta")
    device = torch.device("mps")
    uploads = []
    original = torch.Tensor.to

    def track(tensor, *args, **kwargs):
        if args and args[0] == device and tensor.device.type == "cpu":
            uploads.append(tensor.nbytes)
        return original(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", track)
        loading.load_weights(target, path, device)
    loaded = target.state_dict()
    assert loaded["blocks.1.q_proj.weight"].dtype == torch.float16
    assert loaded["pixel_blocks.0.adaln.weight"].dtype == torch.bfloat16
    assert loaded["y_embedder.layer_blocks.0.norm1.weight"].dtype == torch.float32
    assert sum(uploads) == sum(t.nbytes for t in loaded.values())
    for key, tensor in loaded.items():
        expected = weights[key].to(device).to(tensor.dtype).cpu()
        assert tensor.cpu().contiguous().view(torch.uint8).equal(expected.contiguous().view(torch.uint8)), key


@requires_mps
def test_cancelled_load_bounds_cpu_staging_and_joins_workers(tmp_path, monkeypatch):
    from iris_metal.server import Cancelled

    model = torch.nn.Sequential(*(torch.nn.Linear(16, 16, bias=False) for _ in range(20)))
    path = tmp_path / "model.safetensors"
    save_file(model.state_dict(), path)
    model.to_empty(device="meta")
    device = torch.device("mps")
    caller = threading.current_thread()
    workers = set()
    lock = threading.Lock()
    uploads = []
    converted = 0
    peak = 0
    original = torch.Tensor.to
    # Limit the window to two converted weights, smaller than the tensor-count cap.
    budget = 2 * 16 * 16 * 2
    monkeypatch.setattr(loading, "_STAGING_BYTES", budget)

    def track(tensor, *args, **kwargs):
        nonlocal converted, peak
        result = original(tensor, *args, **kwargs)
        with lock:
            if result.device.type == "cpu" and result.dtype == torch.float16:
                workers.add(threading.current_thread())
                converted += result.nbytes
                peak = max(peak, converted)
            elif result.device.type == "mps":
                assert threading.current_thread() is caller
                uploads.append(weakref.ref(result))
                converted -= tensor.nbytes
        return result

    def cancel():
        assert threading.current_thread() is caller
        if len(uploads) == 4:
            raise Cancelled

    monkeypatch.setattr(torch.Tensor, "to", track)
    with pytest.raises(Cancelled) as error:
        loading.load_weights(model, path, device, raise_if_cancelled=cancel)
    assert len(uploads) == 4 and 0 < peak <= budget
    assert error.traceback and all(ref() is None for ref in uploads)
    assert workers and all(not thread.is_alive() for thread in workers)
    assert all(p.is_meta for p in model.parameters())


@pytest.mark.parametrize("length", [0, 2**26 + 1, 100])
def test_safetensors_header_length_is_bounded(tmp_path, length):
    path = tmp_path / "weights"
    path.write_bytes(length.to_bytes(8, "little") + b"{}")
    with path.open("rb") as file, pytest.raises(ValueError, match="length"):
        loading.read_header(file)


@pytest.mark.parametrize(
    "dtype,shape,offsets",
    [
        ("I32", [1], [0, 4]),
        ("F32", [-1], [0, 4]),
        ("F32", [True], [0, 4]),
        ("BF16", [1], [0, 4]),
        ("F16", [2], [-1, 3]),
        ("F32", [1], [1, 5]),
        ("F32", [1], [4, 0]),
    ],
)
def test_safetensors_rejects_invalid_tensor_ranges(tmp_path, dtype, shape, offsets):
    import json

    path = tmp_path / "weights"
    header = json.dumps({"weight": {"dtype": dtype, "shape": shape, "data_offsets": offsets}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    with path.open("rb") as file, pytest.raises(ValueError, match="weight"):
        loading.read_header(file)


def test_cpu_reads_in_offset_order_and_retries_short_reads(tmp_path, monkeypatch):
    import json

    model = torch.nn.Sequential(torch.nn.Linear(2, 1, device="meta"))
    path = tmp_path / "weights"
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "0.bias": {"dtype": "BF16", "shape": [1], "data_offsets": [4, 6]},
            "0.weight": {"dtype": "F16", "shape": [1, 2], "data_offsets": [0, 4]},
        }
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes.fromhex("003c00c04040"))
    offsets = []
    preadv = loading.os.preadv

    def read(fd, buffers, offset):
        offsets.append(offset - 8 - len(header))
        return preadv(fd, [buffers[0][:2]], offset)

    monkeypatch.setattr(loading.os, "preadv", read)
    loading.load_weights(model, path, torch.device("cpu"), torch.float32)
    assert offsets == [0, 2, 4]
    assert model[0].weight.tolist() == [[1.0, -2.0]]
    assert model[0].bias.tolist() == [3.0]


@requires_mps
def test_bf16_load_reads_even_matching_dtype_in_workers(tmp_path, monkeypatch):
    model = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16) for _ in range(8)))
    path = tmp_path / "weights"
    save_file(model.state_dict(), path)
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False, device="meta") for _ in range(8)))
    reads = []
    preadv = loading.os.preadv

    def read(fd, buffers, offset):
        reads.append((threading.current_thread(), len(buffers[0])))
        return preadv(fd, buffers, offset)

    monkeypatch.setattr(loading.os, "preadv", read)
    loading.load_weights(target, path, torch.device("mps"), torch.bfloat16)
    assert sum(size for _, size in reads) == 8 * 8 * 8 * 2
    assert all(not worker.is_alive() for worker, _ in reads)
    for source, loaded in zip(model.parameters(), target.parameters(), strict=True):
        assert torch.equal(source, loaded.cpu())


def test_model_inspection_is_offline_and_counts_distinct_files(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("network access"))
    monkeypatch.setattr(cache.constants, "HF_HUB_CACHE", str(tmp_path / "not/yet/created"))
    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda *a, **k: None)
    for folder in ["", "turbo", "depth", "upscaler"]:
        root = tmp_path / folder
        root.mkdir(exist_ok=True)
        (root / "config.yaml").write_text("{}")
        (root / "model.safetensors").write_bytes(b"1234")
    (tmp_path / "duplicate").symlink_to(tmp_path / "model.safetensors")
    (tmp_path / "turbo/distill.yaml").write_text("dmd")
    (tmp_path / "depth/empty_prompt.safetensors").write_bytes(b"x")
    report = cache.inspect_models(str(tmp_path), weights=str(tmp_path))
    assert report["free_bytes"] > 0 and report["cache_dir"] == str((tmp_path / "not/yet/created").resolve())
    assert not (tmp_path / "not").exists()
    models = {m["id"]: m for m in report["models"]}
    assert set(models) == {"qwen3_vl", "turbo", "original", "depth", "upscaler"}
    assert models["original"]["installed_bytes"] == 6 and not models["original"]["ready"]
    assert models["turbo"]["state"] == "installed" and not models["turbo"]["ready"]
    assert models["depth"]["ready"] and models["depth"]["installed_bytes"] == 7
    assert models["upscaler"]["state"] == "missing" and models["upscaler"]["installed_bytes"] == 0
    assert models["qwen3_vl"]["state"] == "missing"


def test_catalog_distinguishes_standalone_task_and_missing_local_sources(tmp_path):
    for name in ("model.safetensors", "empty_prompt.safetensors"):
        (tmp_path / name).write_text("fixture")
    for task, ready in [("restoration", "upscaler"), ("depth", "depth"), ("other", None)]:
        (tmp_path / "config.yaml").write_text(f"task: {{name: {task}}}")
        report = cache.inspect_models(checkpoint=str(tmp_path / "missing"), weights=str(tmp_path))
        models = {entry["id"]: entry for entry in report["models"]}
        assert models["original"]["state"] == "missing"
        for mid in ("depth", "upscaler"):
            assert models[mid]["ready"] == (mid == ready)
