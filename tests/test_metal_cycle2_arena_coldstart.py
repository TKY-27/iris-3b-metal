"""Cold loading, shared prompt state and exact Metal workspace reuse on toy weights."""

import gc
import os
import subprocess
import sys
import threading
import types
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from iris3b.config import save_config
from iris3b.models.dit import IrisDiT
from iris_metal import loading, pipeline, server, text
from iris_metal.model import MetalIris
from iris_metal.pipeline import IrisPipeline
from iris_metal.server import Cancelled, JobRunner, Models
from test_metal_engine import (
    RELEASED_TOPOLOGY,
    _bits,
    _inputs,
    _randomized_model,
    _save_checkpoint,
    requires_mps,
)
from test_metal_pipeline import FakeEncoder, _pipeline
from test_metal_startup import AdaptEngine
from test_metal_turbo import write_distill


def test_tokenizer_probe_never_resolves_lazy_attributes(monkeypatch):
    mod = types.ModuleType("transformers")
    mod.__getattr__ = lambda name: pytest.fail(f"unexpected lazy import: {name}")
    monkeypatch.setitem(sys.modules, "transformers", mod)
    assert not text._transformers_tokenizer_patched()
    mod.AutoTokenizer = None
    assert text._transformers_tokenizer_patched()


@pytest.mark.parametrize("fail", [False, True])
def test_encoder_releases_slots_before_emptying_pool(monkeypatch, fail):
    encoder = object.__new__(text.StreamingQwen3VLEncoder)
    encoder.device = torch.device("mps")
    encoder._buffers, encoder._sources, encoder._readers = [object()] * 3, [object()] * 3, {}
    events = []

    def encode(*args):
        if fail:
            raise Cancelled
        return "encoded"

    def empty():
        assert not encoder._buffers and not encoder._sources
        events.append("empty")

    monkeypatch.setattr(encoder, "_encode", encode)
    monkeypatch.setattr(torch.mps, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", empty)
    if fail:
        with pytest.raises(Cancelled):
            encoder.encode(["a"])
    else:
        assert encoder.encode(["a"]) == "encoded"
    assert events == ["sync", "empty"]


def test_cold_meta_init_avoids_symbolic_imports_and_restores_factories():
    script = """
import sys, time, torch
from iris3b.config import ModelConfig
from iris_metal.loading import _fast_meta_init, IrisDiT
cfg = ModelConfig()
start = time.perf_counter()
with _fast_meta_init(), torch.device("meta"):
    model = IrisDiT(cfg)
elapsed = time.perf_counter() - start
assert all(t.is_meta for t in model.parameters())
assert "torch._dynamo" not in sys.modules and "sympy" not in sys.modules
with torch.device("meta"):
    assert torch.randn(1).is_meta
print(elapsed)
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert float(result.stdout) < 0.030


def test_meta_patch_restores_after_exception_and_preserves_cpu_rng():
    def methods():
        return (
            torch.randn,
            torch.nn.Linear.reset_parameters,
            torch.nn.Conv2d.reset_parameters,
            IrisDiT.initialize_weights,
        )

    def build():
        torch.manual_seed(11)
        return [torch.randn(7), torch.nn.Linear(7, 5).weight, torch.nn.Conv2d(1, 2, 3).weight]

    before, expected = methods(), build()
    with pytest.raises(Cancelled), loading._fast_meta_init(), loading._fast_meta_init():
        assert all(_bits(a).equal(_bits(b)) for a, b in zip(build(), expected, strict=True))
        raise Cancelled
    assert methods() == before


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin fcntl")
def test_dit_nocache_is_advisory(tmp_path, monkeypatch):
    import fcntl

    cfg = _save_checkpoint(_randomized_model(), tmp_path)
    calls = []

    def advise(fd, command, value):
        calls.append((os.fstat(fd).st_ino, command, value))
        raise OSError("unsupported")

    monkeypatch.setattr(fcntl, "fcntl", advise)
    loading.load_dit(tmp_path, cfg, torch.device("cpu"))
    assert calls == [((tmp_path / "model.safetensors").stat().st_ino, 48, 1)]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("budget", [16, 80, 256])
def test_direct_reader_casts_arbitrary_chunk_boundaries(tmp_path, monkeypatch, budget, dtype):
    monkeypatch.setattr(loading, "_STAGING_BYTES", budget)
    source = torch.randn(7, 13, generator=torch.Generator().manual_seed(budget))
    path = tmp_path / "chunked"
    path.write_bytes(b"prefix" + source.numpy().tobytes())
    dest = torch.empty_like(source, dtype=dtype)
    info = loading.TensorInfo(6, tuple(source.shape), source.dtype)
    with path.open("rb") as file:
        loading._direct_reader(file.fileno())(info, dtype, dest)
    assert _bits(dest).equal(_bits(source.to(dtype)))


def _checkpoint(path, turbo=False):
    cfg = _save_checkpoint(_randomized_model(7), path)
    save_config(cfg, path / "config.yaml")
    if turbo:
        write_distill(path)


@pytest.mark.parametrize("turbo", [False, True])
def test_patched_loader_owns_cold_load(tmp_path, monkeypatch, turbo):
    _pipeline(tmp_path, monkeypatch)
    if turbo:
        write_distill(tmp_path)
    pipe = IrisPipeline(tmp_path)
    calls = []

    def load(path, cfg, device, dtype=torch.float16):
        calls.append((path, device, dtype))
        return _randomized_model()

    monkeypatch.setattr(pipeline, "load_dit", load)
    encodings, engine = pipe._prepare(["a"])
    assert encodings[0][0].item() == 1 and engine is pipe.engine
    assert calls == [(tmp_path, torch.device("mps"), torch.bfloat16 if turbo else torch.float16)]


@requires_mps
@pytest.mark.parametrize("turbo", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_overlapped_checkpoint_matches_sequential_weights_pixels_and_metadata(
    tmp_path, monkeypatch, turbo, inference
):
    _checkpoint(tmp_path, turbo)
    sequential = IrisPipeline(tmp_path)
    overlapped = IrisPipeline(tmp_path)
    _, _, states, mask = _inputs(1)
    sequential._encodings["a"] = (states, mask)
    kwargs = {} if turbo else dict(steps=2, cfg_scale=1)
    expected = sequential(["a"], height=16, width=24, seed=11, **kwargs)[0]
    # Hold the first reads until encoding starts. A sequential loader would time out.
    caller = threading.current_thread()
    reading, encoding = threading.Event(), threading.Event()
    original = loading.read_into

    def read(fd, offset, dest):
        assert threading.current_thread() is not caller and dest.device.type == "cpu"
        reading.set()
        assert encoding.wait(5)
        original(fd, offset, dest)

    def encode(prompts):
        assert threading.current_thread() is caller and reading.wait(5)
        encoding.set()
        return SimpleNamespace(embeddings=states, mask=mask)

    monkeypatch.setattr(loading, "read_into", read)
    overlapped._text_encoder = SimpleNamespace(encode=encode)
    with torch.inference_mode(inference):
        actual = overlapped(["a"], height=16, width=24, seed=11, **kwargs)[0]
    assert actual.tobytes() == expected.tobytes()
    assert overlapped.last_metadata == sequential.last_metadata
    reference = sequential.engine.dit.state_dict()
    actual_weights = overlapped.engine.dit.state_dict()
    assert actual_weights.keys() == reference.keys()
    for name, tensor in actual_weights.items():
        assert _bits(tensor).equal(_bits(reference[name])), name
    sequential.unload()
    overlapped.unload()


@requires_mps
def test_partial_host_alias_failure_reverts_to_bounded_loader(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    pipe = IrisPipeline(tmp_path)
    refs = []
    original = loading._shared_mps_host_view

    def fail_fourth(*args):
        if len(refs) == 3:
            return None
        pair = original(*args)
        refs.append(weakref.ref(pair[0]))
        return pair

    def encode(prompts):
        assert len(refs) == 3 and all(ref() is None for ref in refs)
        _, _, states, mask = _inputs(1)
        return SimpleNamespace(embeddings=states, mask=mask)

    monkeypatch.setattr(loading, "_shared_mps_host_view", fail_fourth)
    pipe._text_encoder = SimpleNamespace(encode=encode)
    image = pipe(["a"], height=16, width=24, steps=1, cfg_scale=1)[0]
    assert pipe.loaded and image.size == (24, 16)
    pipe.unload()


@requires_mps
@pytest.mark.parametrize("error", [Cancelled, ValueError])
def test_abandoned_encode_joins_workers_before_releasing_all_aliases(tmp_path, monkeypatch, error):
    _checkpoint(tmp_path)
    pipe = IrisPipeline(tmp_path)
    caller, workers, refs = threading.current_thread(), set(), []
    reading, resume = threading.Event(), threading.Event()
    original_view, original_read = loading._shared_mps_host_view, loading.read_into

    def view(*args):
        assert threading.current_thread() is caller
        pair = original_view(*args)
        refs.extend(weakref.ref(t) for t in pair)
        return pair

    def read(fd, offset, dest):
        workers.add(threading.current_thread())
        reading.set()
        assert resume.wait(5)
        original_read(fd, offset, dest)

    tensor_count = len(_randomized_model().state_dict())

    def abort(prompts):
        assert reading.wait(5)
        assert len(refs) == 2 * tensor_count
        resume.set()
        raise error("encoder interrupted")

    monkeypatch.setattr(loading, "_shared_mps_host_view", view)
    monkeypatch.setattr(loading, "read_into", read)
    pipe._text_encoder = SimpleNamespace(encode=abort)
    with pytest.raises(error, match="encoder interrupted") as caught:
        pipe(["a"], height=16, width=16, cfg_scale=1)
    assert caught.traceback and not pipe.loaded and pipe.last_metadata is None
    assert workers and caller not in workers and all(not w.is_alive() for w in workers)
    assert refs and all(ref() is None for ref in refs)


def test_model_switch_reuses_only_compatible_text_state(tmp_path, monkeypatch):
    original = _pipeline(tmp_path, monkeypatch)
    original.encode(["a", "b"])
    write_distill(tmp_path)
    models = Models(original, None, lambda _: IrisPipeline(tmp_path, device="cpu"))
    turbo = models.text_to_image("turbo")
    turbo.encode(["a", "c"])
    assert turbo._encodings is original._encodings and turbo._text_encoder is original._text_encoder
    assert list(original._encodings) == ["b", "a", "c"]
    assert models.text_to_image("original") is original
    assert FakeEncoder.batches == [["a", "b"], ["c"]]
    (tmp_path / "config.yaml").write_text("text_encoder: {max_length: 27}\n")
    other = Models(original, None, lambda _: IrisPipeline(tmp_path, device="cpu")).text_to_image("turbo")
    assert other._encodings is not original._encodings and other._text_encoder is None
    with pytest.raises(ValueError, match="text encoder and device"):
        IrisPipeline(tmp_path, device="cpu", text_cache=original.text_cache)


def test_eviction_by_other_pipeline_never_reuses_stale_adapter_output(tmp_path, monkeypatch):
    original = _pipeline(tmp_path, monkeypatch, cache_size=3)
    other = IrisPipeline(tmp_path, device="cpu", text_cache=original.text_cache)
    engine = AdaptEngine()
    raw = original.encode(["a"])
    assert original._conditioning(["a"], raw, engine).item() == 3
    other.encode(["b", "c", "d"])
    assert "a" not in original._encodings and ("a",) in original._adapted
    other._encodings["a"] = (torch.tensor([[9.0]]), torch.ones(1, 1))
    new = original.encode(["a"])
    assert new[0].serial > raw[0].serial
    assert original._conditioning(["a"], new, engine).item() == 11
    assert original._conditioning(["a"], raw, engine).item() == 3


def test_finished_png_budget_keeps_latest_completion_even_when_oversized(monkeypatch):
    monkeypatch.setattr(server, "MAX_FINISHED_BYTES", 6)
    runner = JobRunner(Models(None, None), 3)
    resume, started = threading.Event(), threading.Event()

    def slow(job):
        started.set()
        assert resume.wait(5)
        return b"oversized"

    try:
        for payload in [b"abc", b"def", b"xy"]:
            job = runner.submit("image", {}, lambda job, payload=payload: payload)
            with runner.lock:
                assert runner.lock.wait_for(lambda job=job: job.status == "done", 5)
        assert [j.png for j in runner.jobs.values()] == [b"def", b"xy"]
        latest = runner.submit("image", {}, slow)
        assert started.wait(5)
        runner.cancel(runner.submit("image", {}, lambda job: None))
        resume.set()
        with runner.lock:
            assert runner.lock.wait_for(lambda: latest.status == "done", 5)
            assert list(runner.jobs) == [latest.id] and latest.png == b"oversized"
    finally:
        resume.set()
        runner.close()


@requires_mps
@pytest.mark.parametrize("k", [1, 2, 7, 8, 9])
def test_short_prompt_avoids_vector_sdpa(k):
    cfg = replace(RELEASED_TOPOLOGY, text_len=300)
    torch.manual_seed(13)
    model = IrisDiT(cfg).eval().requires_grad_(False).to("mps")
    engine = MetalIris(model)
    states = torch.randn(1, 300, cfg.text_lap_num_layers, cfg.text_dim)
    states[:, k:] = 0
    mask = torch.arange(300)[None, :] < k
    lengths = []
    hook = model.y_embedder.register_forward_pre_hook(
        lambda module, inputs: lengths.append(inputs[0].shape[1])
    )
    try:
        actual = engine.encode_text(states, mask)
        reference = engine.encode_text(states.to("mps"), mask.to("mps"))
    finally:
        hook.remove()
    assert lengths == [max(k + 1, 9), 300]
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)


@requires_mps
@pytest.mark.parametrize(
    "dtype,batch,shared,attention",
    [
        (torch.bfloat16, 1, False, None),
        (torch.float16, 1, False, None),
        (torch.float16, 2, False, None),
        (torch.float16, 2, True, None),
        (torch.float16, 2, True, torch.float32),
    ],
)
@torch.no_grad()
def test_arena_matches_unpooled_and_releases_storage(tmp_path, dtype, batch, shared, attention):
    gc.collect()
    torch.mps.empty_cache()
    initial = torch.mps.current_allocated_memory()
    _checkpoint(tmp_path)
    pipe = IrisPipeline(tmp_path)
    model = loading.load_dit(tmp_path, pipe.cfg, pipe.device, dtype)
    engine = pipe._engine = MetalIris(model, attention)
    x, t, states, mask = _inputs(batch, size=28, seed=42)
    x, t = x[..., :20].contiguous().to("mps"), t.to("mps")
    if shared:
        x, t = x[:1].expand_as(x), t[:1].expand_as(t)
    tokens = engine.encode_text(states, mask)

    class Unpooled(MetalIris):
        def _prepare_workspace(self, batch, n_text, n_img):
            self._tokens = torch.empty(batch, n_text + n_img, self.cfg.hidden_size, device=self.device)

    reference = Unpooled(model, attention)
    expected = _bits(reference(x, t, tokens))
    del reference
    assert _bits(engine(x, t, tokens)).equal(expected)
    arena = weakref.ref(engine._workspace)
    assert arena().dtype == torch.uint8
    assert all(
        view.storage_offset() * view.element_size() % 256 == 0
        and view.untyped_storage().data_ptr() == arena().untyped_storage().data_ptr()
        for view in engine._slots.values()
    )
    torch.mps.synchronize()
    used = torch.mps.current_allocated_memory()
    for _ in range(3):
        assert _bits(engine(x, t, tokens)).equal(expected)
        torch.mps.synchronize()
        assert torch.mps.current_allocated_memory() == used
        assert engine._workspace is arena()
    engine.clear_caches()
    assert arena() is None
    assert _bits(engine(x, t, tokens)).equal(expected)
    del engine, model, x, t, tokens
    pipe.unload()
    torch.mps.synchronize()
    assert torch.mps.current_allocated_memory() <= initial
