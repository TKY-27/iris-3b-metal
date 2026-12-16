"""Stand-in engine HTTP compatibility, home-path redaction, and FP32 Turbo loop parity."""

import http.client
import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from iris3b.sampling import generate_few_step
from iris_metal import server as server_module
from iris_metal.model import MetalIris
from iris_metal.pipeline import IrisPipeline, _redact_home
from iris_metal.turbo import TURBO_SIGMAS


def _load_fake_engine():
    path = Path(__file__).resolve().parents[1] / "apps" / "macos" / "fake_engine.py"
    spec = importlib.util.spec_from_file_location("iris_fake_engine", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine(request, monkeypatch):
    monkeypatch.setattr(server_module, "_download", server_module._download)
    monkeypatch.setattr(server_module, "__version__", server_module.__version__)
    fake_engine = _load_fake_engine()
    server = fake_engine.make_server(["--port", "0", *request.param])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _call(server, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@pytest.mark.parametrize("engine", [[]], indirect=True)
def test_fake_engine_default_offers_unload(engine):
    status, health = _call(engine, "GET", "/v1/health")
    assert status == 200
    assert health["supports_unload"] is True
    assert "idle_unload_seconds" in health
    assert _call(engine, "POST", "/v1/unload", b"{}") == (200, {"resident": None, "loaded_model": None})


@pytest.mark.parametrize("engine", [["--no-unload", "--engine-version", "0.7.0"]], indirect=True)
def test_fake_engine_no_unload_answers_like_pre_1_0_engine(engine):
    status, health = _call(engine, "GET", "/v1/health")
    assert status == 200
    assert health["engine_version"] == "0.7.0"
    assert "supports_unload" not in health
    assert "idle_unload_seconds" not in health
    assert health["api_version"] == 1
    assert _call(engine, "POST", "/v1/unload", b"{}") == (404, {"error": "unknown endpoint"})


def test_redact_home_replaces_user_home_prefix_without_leaking_username():
    home = Path.home().resolve()
    assert _redact_home(home) == "~"
    assert _redact_home(home / ".cache" / "huggingface" / "iris-3b") == "~/.cache/huggingface/iris-3b"
    assert _redact_home(Path("/System/Library")) == str(Path("/System/Library").resolve())


def test_turbo_pipeline_preclamp_sample_is_fp32_bitwise_equal_to_generate_few_step(tmp_path, monkeypatch):
    import iris_metal.pipeline as pipeline_mod
    from test_metal_engine import _inputs, _randomized_model
    from test_metal_pipeline import _pipeline
    from test_metal_turbo import write_distill

    _pipeline(tmp_path, monkeypatch)
    write_distill(tmp_path)
    pipe = IrisPipeline(tmp_path, device="cpu")
    dit = _randomized_model()
    engine = pipe._engine = MetalIris(dit, attention_dtype=torch.float32)
    _, _, states, mask = _inputs(batch=1)
    pipe._encodings["cat"] = (states, mask)

    captured = []
    orig_to_images = pipeline_mod.to_images

    def capture_to_images(samples, *, clamped=False):
        captured.append(samples.detach().clone())
        return orig_to_images(samples, clamped=clamped)

    monkeypatch.setattr(pipeline_mod, "to_images", capture_to_images)
    pipe(["cat"], height=16, width=24, seed=11)
    assert len(captured) == 1

    cond = engine.encode_text(states, mask)

    class Wrapped:
        cfg = dit.cfg

        def parameters(self):
            return dit.parameters()

        def __call__(self, x, t, y, y_mask):
            return SimpleNamespace(x=engine(x, t, cond))

    class Enc:
        def encode(self, prompts):
            return SimpleNamespace(embeddings=states, mask=mask)

    ref_captured = []
    noise = torch.randn(1, 3, 16, 24, generator=torch.Generator().manual_seed(11))
    generate_few_step(
        Wrapped(),
        Enc(),
        ["cat"],
        16,
        24,
        list(TURBO_SIGMAS),
        device="cpu",
        noise=noise,
        check=lambda clean: ref_captured.append(clean.detach().clone()),
    )
    assert len(ref_captured) == 1
    assert captured[0].view(torch.int32).equal(ref_captured[0].view(torch.int32))
