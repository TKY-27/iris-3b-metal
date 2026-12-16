"""Tiny inference checks for the reusable workspace and cooperative cancellation."""

import threading
import weakref

import pytest
import torch
from PIL import Image

from iris3b.downstream.depth import IrisDepth
from iris3b.models.dit import IrisDiT
from iris_metal import cli, kernels, tasks
from iris_metal.loading import linear_dtypes
from iris_metal.model import MetalIris
from iris_metal.pipeline import IrisPipeline
from iris_metal.server import Cancelled, JobRunner, Models, depth_job
from test_metal_engine import RELEASED_TOPOLOGY, _bits, _inputs, _randomized_model, requires_mps
from test_metal_tasks import _export
from test_metal_turbo import write_distill


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float32),
        pytest.param("mps", torch.float16, marks=requires_mps),
        pytest.param("mps", torch.bfloat16, marks=requires_mps),
    ],
)
@pytest.mark.parametrize("batch,shared", [(1, False), (2, False), (2, True)])
@torch.no_grad()
def test_pixel_strips_and_reused_workspace_are_bitwise_exact(device, dtype, batch, shared):
    model = _randomized_model(seed=7)
    plan = linear_dtypes(model, dtype)
    for name, param in model.named_parameters():
        param.data = param.to(plan.get(name, torch.float32))
    engine = MetalIris(model.to(device))
    x, t, states, mask = _inputs(batch, size=28, seed=42)
    x, t = x[..., :20].to(device), t.to(device)
    if shared:
        x, t = x[:1].expand_as(x), t[:1].expand_as(t)
    text = engine.encode_text(states, mask)
    pristine = text.clone()
    # One strip per image vs 3+3+1 patch rows. The last strip isn't full.
    with torch.inference_mode():
        original = engine(x, t, text)
    expected = _bits(original).clone()
    workspace = weakref.ref(engine._tokens)
    engine.PIXEL_TILE_PATCHES = 15
    engine(x + 1, t, text)
    assert workspace() is engine._tokens and workspace() is not None
    assert _bits(engine(x, t, text)).equal(expected)
    assert _bits(original).equal(expected)
    assert _bits(text).equal(_bits(pristine))
    engine.clear_caches()
    assert workspace() is None
    assert _bits(engine(x, t, text)).equal(expected)


def test_optional_attention_may_decline_a_shape(monkeypatch):
    engine = MetalIris(_randomized_model())
    x, t, states, mask = _inputs()
    text = engine.encode_text(states, mask)
    monkeypatch.delattr(kernels, "flash_attn_gqa_gated", raising=False)
    expected = engine(x, t, text)
    calls = []

    def unsupported(q, k, v, gate):
        calls.append((q.shape[1], k.shape[1]))
        return None

    monkeypatch.setattr(kernels, "flash_attn_gqa_gated", unsupported, raising=False)
    assert _bits(engine(x, t, text)).equal(_bits(expected))
    assert any(nq < nk for nq, nk in calls)

    def fused(q, k, v, gate):
        return engine._gate_and_merge(engine._sdpa(q, k, v), gate)

    monkeypatch.setattr(kernels, "flash_attn_gqa_gated", fused)
    assert _bits(engine(x, t, text)).equal(_bits(expected))


@pytest.mark.parametrize("turbo", [False, True])
def test_cancel_before_submitting_another_forward(tmp_path, monkeypatch, turbo):
    (tmp_path / "config.yaml").write_text("model: {}\n")
    if turbo:
        write_distill(tmp_path)
    pipe = IrisPipeline(tmp_path, device="cpu")
    engine = pipe._engine = MetalIris(_randomized_model())
    _, _, states, mask = _inputs(batch=1)
    pipe._encodings["test"] = (states, mask)
    forwards = []

    def forward(x, t, text):
        forwards.append(t)
        return torch.zeros_like(x)

    monkeypatch.setattr(engine, "_forward", forward)

    def check():
        if forwards:
            raise Cancelled

    options = {} if turbo else {"cfg_scale": 1, "steps": 4}
    with pytest.raises(Cancelled):
        pipe(["test"], height=16, width=16, raise_if_cancelled=check, **options)
    assert len(forwards) == 1 and pipe.last_metadata is None


def test_depth_loader_receives_worker_cancellation(tmp_path, monkeypatch):
    _export(tmp_path, IrisDepth(RELEASED_TOPOLOGY), {"name": "depth"})
    entered = threading.Event()
    resume = threading.Event()

    def loading(*args, raise_if_cancelled):
        entered.set()
        resume.wait(2)
        raise_if_cancelled()
        pytest.fail("load continued after cancellation")

    monkeypatch.setattr(tasks, "load_weights", loading)
    models = Models(None, lambda task, **kwargs: cli.load_task(task, str(tmp_path), **kwargs))
    runner = JobRunner(models, 1)
    try:
        job = runner.submit("depth", {}, depth_job(models, Image.new("RGB", (16, 16)), 16))
        assert entered.wait(2)
        runner.cancel(job)
        resume.set()
        with runner.lock:
            assert runner.lock.wait_for(lambda: job.status == "cancelled", 2)
        assert models.resident is None and job.png is None
    finally:
        resume.set()
        runner.close()


def test_cancel_after_last_tile_skips_colour_fix_and_does_not_poison_next_request(tmp_path, monkeypatch):
    from iris3b.downstream import restoration

    _export(tmp_path, IrisDiT(RELEASED_TOPOLOGY), {"name": "restoration", "tile": 32, "sigma": 0.5})
    restorer = tasks.MetalRestorer(tmp_path, device="cpu")
    image = Image.new("RGB", (8, 8))
    ran = []

    def predict(x, t, text):
        ran.append("tile")
        return torch.zeros_like(x)

    def check():
        if ran:
            raise Cancelled

    def color_fix(content, reference):
        ran.append("colour")
        return content

    restorer.engine = predict
    monkeypatch.setattr(restoration, "wavelet_color_fix", color_fix)
    with pytest.raises(Cancelled):
        restorer(image, raise_if_cancelled=check)
    assert ran == ["tile"]
    restorer(image)
    assert ran == ["tile", "tile", "colour"]


@requires_mps
@torch.no_grad()
def test_direct_final_kernel_offsets_span_both_cfg_images(monkeypatch):
    import iris_metal.model as module

    model = _randomized_model()
    plan = linear_dtypes(model, torch.bfloat16)
    for name, param in model.named_parameters():
        param.data = param.to(plan.get(name, torch.float32))
    engine = MetalIris(model.to("mps"))
    x, t, states, mask = _inputs(batch=2, size=28)
    text = engine.encode_text(states, mask)
    x = x[:1, ..., :20].to("mps").expand(2, -1, -1, -1)
    t = t[:1].to("mps").expand(2)
    expected = engine(x, t, text)
    engine.PIXEL_TILE_PATCHES = 15
    offsets = []

    def direct(pixels, *args, batch, grid, patch, patch_offset, out):
        offsets.append(patch_offset)
        image, index = divmod(patch_offset, grid[0] * grid[1])
        assert batch == 2 and index % grid[1] == 0
        strip = kernels.pixel_mlp_final(
            pixels, *args, batch=1, grid=(len(pixels) // grid[1], grid[1]), patch=patch
        )
        row = index // grid[1] * patch
        out[image, :, row : row + strip.shape[2]].copy_(strip[0])
        return out

    monkeypatch.setattr(module, "pixel_mlp_final", direct)
    assert _bits(engine(x, t, text)).equal(_bits(expected))
    assert offsets == [0, 15, 30, 35, 50, 65]
