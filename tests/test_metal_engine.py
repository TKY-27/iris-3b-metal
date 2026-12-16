import os

import pytest
import torch
from safetensors.torch import save_file

from iris3b.config import Config, ModelConfig, PixelStageConfig
from iris3b.models.dit import IrisDiT
from iris_metal.kernels import (
    _pixel_pos_1d,
    gated_attn_transpose_,
    gated_residual_norm_modulate_,
    gated_residual_rms_norm_,
    pixel_embed_norm,
    pixel_mlp_,
    pixel_mlp_final,
    pixel_rms_norm,
    qk_norm_rope_nhd,
    qk_norm_rope_reference,
    rms_norm_modulate,
    silu_mul_,
)
from iris_metal.loading import linear_dtypes, load_dit
from iris_metal.model import MetalIris, _add_mod_bias, require_finite

# GitHub's macOS runners have a virtual GPU on which some MPS kernels neither compile nor
# match an Apple Silicon GPU; CI sets IRIS_SKIP_GPU_TESTS.
requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)

# the released Iris-3B topology at toy width; heads stay 128 wide like the release
RELEASED_TOPOLOGY = ModelConfig(
    block="single_stream",
    dual_depth=1,
    hidden_size=256,
    depth=3,
    num_heads=2,
    num_kv_heads=1,
    gated_attention=True,
    sandwich_norm=True,
    patch_size=4,
    modulation="shared_bias",
    adaln_zero_init=False,
    rope_aspect="isotropic",
    text_dim=64,
    text_len=16,
    text_adapter="lap_blocks2",
    text_lap_num_layers=3,
    text_lap_num_heads=4,
    repa_layer=1,
    pixel=PixelStageConfig(depth=2, hidden_size=16, attn_hidden_size=256, num_heads=2, modulation="post"),
)


def _randomized_model(seed: int = 0) -> IrisDiT:
    torch.manual_seed(seed)
    model = IrisDiT(RELEASED_TOPOLOGY).eval()
    with torch.no_grad():
        # default init leaves the head at zero; perturb everything so every path matters
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    return model


def _inputs(batch: int = 2, size: int = 24, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    cfg = RELEASED_TOPOLOGY
    x = torch.randn(batch, 3, size, size, generator=gen)
    t = torch.tensor([125.0, 850.0][:batch])
    states = torch.randn(batch, cfg.text_len, cfg.text_lap_num_layers, cfg.text_dim, generator=gen)
    mask = torch.zeros(batch, cfg.text_len, dtype=torch.long)
    mask[0, :5] = 1
    mask[-1, :11] = 1
    return x, t, states * mask[:, :, None, None], mask


def test_fp32_forward_matches_upstream():
    model = _randomized_model()
    x, t, states, mask = _inputs()
    with torch.no_grad():
        expected = model(x, t, states, y_mask=mask).x
        engine = MetalIris(model)
        actual = engine(x, t, engine.encode_text(states, mask))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_non_square_grid_matches_upstream():
    model = _randomized_model()
    x, t, states, mask = _inputs()
    x = x[..., :16]  # 6 x 4 patch grid
    with torch.no_grad():
        expected = model(x, t, states, y_mask=mask).x
        engine = MetalIris(model)
        actual = engine(x, t, engine.encode_text(states, mask))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


DTYPES = [torch.float32, torch.bfloat16, torch.float16]


@requires_mps
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out_dtype", DTYPES)
def test_qk_norm_rope_nhd_kernel_matches_reference(dtype, out_dtype):
    # every pair is reachable: trunk or pixel-stage projections times --attention
    gen = torch.Generator().manual_seed(0)
    batch, tokens, heads = 2, 37, 3
    fused = torch.randn(batch, tokens, 2 * heads * 128, generator=gen).to("mps", dtype)
    weight = (torch.rand(128, generator=gen) + 0.5).to("mps")
    angles = torch.rand(tokens + 5, 64, generator=gen) * 6.0
    cis = torch.stack((angles.cos(), angles.sin()), dim=-1).to("mps").contiguous()

    out = torch.zeros(batch, tokens + 5, heads, 128, device="mps", dtype=out_dtype)
    qk_norm_rope_nhd(
        fused,
        weight,
        cis,
        1e-6,
        heads,
        col_offset=heads * 128,
        out=out,
        offset=5,
        cis_offset=5,
    )
    expected = qk_norm_rope_reference(
        fused[..., heads * 128 :].float(), weight, cis[5:, :, 0], cis[5:, :, 1], 1e-6
    ).transpose(1, 2)
    tolerance = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 8e-3}[out_dtype]
    torch.testing.assert_close(out[:, 5:].float(), expected, rtol=tolerance, atol=1e-5)
    assert torch.all(out[:, :5] == 0)
    if dtype == out_dtype:
        inplace_in = fused[..., heads * 128 :].contiguous()
        inplace_out = qk_norm_rope_nhd(inplace_in, weight, cis, 1e-6, heads, cis_offset=5, inplace=True)
        assert inplace_out.data_ptr() == inplace_in.data_ptr()
        assert _bits(inplace_out).equal(_bits(out[:, 5:]))


@requires_mps
def test_mps_forward_matches_upstream():
    model = _randomized_model()
    x, t, states, mask = _inputs()
    with torch.no_grad():
        expected = model(x, t, states, y_mask=mask).x
        engine = MetalIris(model.to("mps"))
        text = engine.encode_text(states, mask)
        actual = engine(x.to("mps"), t.to("mps"), text).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


@requires_mps
@pytest.mark.parametrize("branch_dtype", [torch.float32, torch.bfloat16])
def test_row_kernels_match_reference(branch_dtype):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, 7, 384, generator=gen)
    branch = torch.randn(2, 7, 384, generator=gen).to(branch_dtype)
    weight = torch.rand(384, generator=gen) + 0.5
    shift, scale, gate = (torch.randn(2, 1, 384, generator=gen) for _ in range(3))
    to_mps = lambda *ts: [t.to("mps") for t in ts]  # noqa: E731

    expected = rms_norm_modulate(x, weight, shift, scale, 1e-6, torch.bfloat16)
    actual = rms_norm_modulate(*to_mps(x, weight, shift, scale), 1e-6, torch.bfloat16)
    torch.testing.assert_close(actual.cpu(), expected, rtol=8e-3, atol=1e-5)

    expected = gated_residual_rms_norm_(x.clone(), branch, weight, gate, 1e-6)
    actual = gated_residual_rms_norm_(*to_mps(x.clone(), branch, weight, gate), 1e-6)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


def _modulation_layouts(batch: int, width: int, gen: torch.Generator) -> dict[str, list[torch.Tensor]]:
    """(shift, scale, gate) as contiguous rows, chunks of one [B, 1, 6D] tensor (strided,
    offset), a batch-broadcast expand (stride 0), and a misaligned view the wrapper must copy."""
    mods = torch.randn(batch, 1, 6 * width, generator=gen).to("mps")
    chunks = list(mods.chunk(6, dim=-1)[:3])
    one = torch.randn(1, 1, 3 * width, generator=gen).to("mps")
    padded = torch.randn(batch * 3 * width + 1, generator=gen).to("mps")
    misaligned = [padded[1 + i * batch * width :][: batch * width].view(batch, 1, width) for i in range(3)]
    return {
        "contiguous": [c.contiguous() for c in chunks],
        "chunks": chunks,
        "expanded": [c.expand(batch, 1, width) for c in one.chunk(3, dim=-1)],
        "misaligned": misaligned,
    }


@requires_mps
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_row_kernels_read_strided_modulation_exactly(batch):
    from iris_metal.kernels import _per_batch

    gen = torch.Generator().manual_seed(batch)
    width = 384
    x = torch.randn(batch, 5, width, generator=gen).to("mps")
    branch = torch.randn(batch, 5, width, generator=gen).to("mps", torch.bfloat16)
    weight = (torch.rand(width, generator=gen) + 0.5).to("mps")
    for name, (shift, scale, gate) in _modulation_layouts(batch, width, gen).items():
        dense = [t.contiguous() for t in (shift, scale, gate)]
        expected = rms_norm_modulate(x, weight, dense[0], dense[1], 1e-6, torch.float16)
        actual = rms_norm_modulate(x, weight, shift, scale, 1e-6, torch.float16)
        assert actual.view(torch.int16).equal(expected.view(torch.int16)), name
        expected = gated_residual_rms_norm_(x.clone(), branch, weight, dense[2], 1e-6)
        actual = gated_residual_rms_norm_(x.clone(), branch, weight, gate, 1e-6)
        assert actual.view(torch.int32).equal(expected.view(torch.int32)), name
        rows, _ = _per_batch(gate, batch, width)
        in_place = rows.untyped_storage().data_ptr() == gate.untyped_storage().data_ptr()
        assert in_place == (name != "misaligned"), name


@requires_mps
def test_kernels_reject_non_fp32_gains():
    x = torch.randn(1, 4, 128, device="mps")
    gain = torch.ones(128, device="mps", dtype=torch.bfloat16)
    zeros = torch.zeros(1, 1, 128, device="mps")
    with pytest.raises(ValueError, match="FP32"):
        rms_norm_modulate(x, gain, zeros, zeros, 1e-6, torch.bfloat16)


@requires_mps
def test_pixel_kernels_match_reference():
    gen = torch.Generator().manual_seed(0)
    bf16 = torch.bfloat16
    pixels = torch.randn(5, 256, 16, generator=gen).to(bf16)
    branch = torch.randn(5, 256, 16, generator=gen).to(bf16)
    mods = (torch.randn(5, 256, 64, generator=gen) * 0.3).to(bf16)
    norm_weight, next_weight = (torch.rand(16, generator=gen) + 0.5 for _ in range(2))
    fc1, fc2 = torch.nn.Linear(16, 64).to(bf16), torch.nn.Linear(64, 16).to(bf16)

    expected_pixels = pixels.clone()
    expected = pixel_mlp_(expected_pixels, branch, mods, norm_weight, fc1, fc2, next_weight, 1e-6)
    actual_pixels = pixels.to("mps")
    actual = pixel_mlp_(
        actual_pixels,
        branch.to("mps"),
        mods.to("mps"),
        norm_weight.to("mps"),
        fc1.to("mps"),
        fc2.to("mps"),
        next_weight.to("mps"),
        1e-6,
    )
    # one BF16 ulp where rounding order differs
    torch.testing.assert_close(actual_pixels.cpu(), expected_pixels, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        pixel_rms_norm(pixels.to("mps"), norm_weight.to("mps"), 1e-6).cpu(),
        pixel_rms_norm(pixels, norm_weight, 1e-6),
        rtol=1e-2,
        atol=1e-2,
    )


@requires_mps
@pytest.mark.parametrize(
    "parameter",
    ["norm_gain", "next_gain", "fc1_bias", "fc2_bias", "final_norm_gain", "head_weight", "head_bias"],
)
def test_pixel_kernels_reject_short_parameter_buffers(parameter, monkeypatch):
    import iris_metal.kernels as kernels

    def forbidden():
        pytest.fail("invalid buffers reached Metal compilation")

    monkeypatch.setattr(kernels, "_library", forbidden)
    pixels = torch.zeros(1, 16, 16, device="mps", dtype=torch.bfloat16)
    gain = torch.ones(16, device="mps")
    mods = torch.zeros(1, 16, 64, device="mps", dtype=torch.bfloat16)
    fc1 = torch.nn.Linear(16, 64, device="mps", dtype=torch.bfloat16)
    fc2 = torch.nn.Linear(64, 16, device="mps", dtype=torch.bfloat16)
    if parameter in ("final_norm_gain", "head_weight", "head_bias"):
        head = torch.nn.Linear(16, 3, device="mps", dtype=torch.bfloat16)
        if parameter == "head_weight":
            head.weight = torch.nn.Parameter(head.weight[:, :8].contiguous())
        elif parameter == "head_bias":
            head.bias = torch.nn.Parameter(head.bias[:1].contiguous())
        with pytest.raises(ValueError, match="gain width|pixel-stage widths"):
            pixel_mlp_final(
                pixels,
                pixels.clone(),
                mods,
                gain,
                fc1,
                fc2,
                gain[:1] if parameter == "final_norm_gain" else gain,
                head,
                1e-6,
                1e-6,
                batch=1,
                grid=(1, 1),
                patch=4,
            )
        return
    if parameter in ("fc1_bias", "fc2_bias"):
        layer = fc1 if parameter == "fc1_bias" else fc2
        layer.bias = torch.nn.Parameter(layer.bias[:1])
    with pytest.raises(ValueError, match="gain width|pixel-stage widths"):
        pixel_mlp_(
            pixels,
            pixels.clone(),
            mods,
            gain[:1] if parameter == "norm_gain" else gain,
            fc1,
            fc2,
            gain[:1] if parameter == "next_gain" else gain,
            1e-6,
        )


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _save_checkpoint(model: IrisDiT, directory) -> Config:
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, directory / "model.safetensors")
    return Config(model=RELEASED_TOPOLOGY)


def test_load_dit_precision_plan(tmp_path):
    model = _randomized_model()
    loaded = load_dit(tmp_path, _save_checkpoint(model, tmp_path), torch.device("cpu"))
    linear = linear_dtypes(loaded, torch.float16)
    for name, param in loaded.named_parameters():
        assert param.dtype == linear.get(name, torch.float32), name
        torch.testing.assert_close(param, model.get_parameter(name).to(param.dtype), rtol=0, atol=0)
    assert linear["blocks.1.q_proj.weight"] == torch.float16  # trunk
    assert linear["pixel_blocks.0.adaln.weight"] == torch.bfloat16  # pixel stage: range
    assert linear["y_embedder.refiner.proj.weight"] == torch.bfloat16  # text adapter
    engine = MetalIris(loaded)  # the plan is exactly what the engine accepts
    assert (engine.dtype, engine.pixel_dtype, engine.text_dtype) == (
        torch.float16,
        torch.bfloat16,
        torch.bfloat16,
    )


@requires_mps
def test_default_path_is_within_20_percent_of_upstream_autocast_error(tmp_path):
    """The default configuration (FP16 trunk, BF16 pixel stage, fused kernels, FP16
    attention) against upstream under BF16 autocast, both measured against FP32."""
    model = _randomized_model()
    x, t, states, mask = _inputs()
    with torch.no_grad():
        exact = model(x, t, states, y_mask=mask).x
        gpu = [x.to("mps"), t.to("mps"), states.to("mps")]
        upstream = model.to("mps")
        with torch.autocast("mps", dtype=torch.bfloat16):
            reference = upstream(*gpu, y_mask=mask.to("mps")).x.float().cpu()
        engine = MetalIris(
            load_dit(tmp_path, _save_checkpoint(model.cpu(), tmp_path), torch.device("mps")),
            attention_dtype=torch.float16,
        )
        actual = engine(gpu[0], gpu[1], engine.encode_text(states, mask)).cpu()
    reference_error = _relative_error(reference, exact)
    assert 0 < reference_error < 0.05
    assert _relative_error(actual, exact) < 1.2 * reference_error


def test_require_finite_rejects_overflow():
    ok = torch.zeros(2, 3)
    assert require_finite(ok) is ok
    for bad in (float("inf"), float("nan")):
        with pytest.raises(FloatingPointError):
            require_finite(torch.tensor([0.0, bad]))


@pytest.mark.parametrize("options", [{"col_offset": -1}, {"offset": -1}, {"cis_offset": -1}, {"heads": 0}])
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_qk_norm_rope_nhd_rejects_invalid_pointer_offsets(options, device):
    x = torch.ones(1, 2, 128, device=device)
    weight = torch.ones(128, device=device)
    cis = torch.ones(2, 64, 2, device=device)
    kwargs = {"heads": 1, **options}
    with pytest.raises(ValueError, match="positive.*nonnegative"):
        qk_norm_rope_nhd(x, weight, cis, 1e-6, **kwargs)


def _old_rms_norm(norm, x):
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    return norm.weight * normed.to(x.dtype)


def _bits(t):
    return t.detach().contiguous().cpu().view(torch.uint8)


def _count_copies(fn):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        copies = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            Count.copies += func.overloadpacket is torch.ops.aten._to_copy
            return func(*args, **(kwargs or {}))

    with Count():
        fn()
    return Count.copies


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rms_norm_inference_reuses_one_fp32_copy_bitwise(device, dtype):
    from iris3b.nn.norms import RMSNorm

    gen = torch.Generator().manual_seed(4)
    norm = RMSNorm(128).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(128, generator=gen) + 0.5)
    projection = torch.randn(2, 7, 4 * 128, generator=gen).to(device, dtype)
    projection[0, 0] = -0.0  # signed zeros survive normalization
    projection[0, 1] = 0.0
    heads = projection.reshape(2, 7, 4, 128)
    for x in (heads, heads[:, 3:], projection.reshape(14, 4, 128).transpose(0, 1)):
        with torch.no_grad():
            assert _bits(norm(x)).equal(_bits(_old_rms_norm(norm, x)))
            saved = _count_copies(lambda x=x: _old_rms_norm(norm, x)) - _count_copies(lambda x=x: norm(x))
        assert saved == (dtype != torch.float32)
    x = heads.detach().float().requires_grad_(True).to(dtype)  # grad-enabled path is untouched
    leaf = x.detach().requires_grad_(True)
    expected = torch.autograd.grad(_old_rms_norm(norm, leaf).square().sum(), (leaf, norm.weight))
    actual = torch.autograd.grad(norm(leaf).square().sum(), (leaf, norm.weight))
    assert all(_bits(a).equal(_bits(e)) for a, e in zip(actual, expected, strict=True))


def test_solver_reuses_one_cfg_text_batch_only_when_asked():
    from iris3b.flow.solver import FlowDPMSolver

    texts, times = [], []

    def velocity(x, t, text):
        texts.append(text)
        times.append(t)
        return x * 0.5 + text.mean() + t[:, None, None, None] * 1e-4

    gen = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 8, 8, generator=gen)
    cond, uncond = torch.randn(2, 4, generator=gen), torch.randn(2, 4, generator=gen)
    results = []
    for reuse in (False, True):
        texts.clear()
        solver = FlowDPMSolver(velocity, cfg_scale=3.0, cfg_interval=(0.2, 0.9), reuse_cfg_text=reuse)
        results.append(solver.sample(z, cond, uncond, steps=6, shift=4.0))
        guided = [text for text in texts if text is not cond]
        assert len(guided) < len(texts)  # the interval leaves unguided steps
        assert all(text.equal(torch.cat([uncond, cond])) for text in guided)
        assert len({id(text) for text in guided}) == (1 if reuse else len(guided))
        assert solver._cfg_text is None
    assert results[0].view(torch.int32).equal(results[1].view(torch.int32))
    for t in times:
        assert t.dtype == torch.float32 and t.unique().numel() == 1


def test_shape_caches_are_bounded_at_inference_and_rebuilt_exactly():
    from iris3b.nn.embeddings import SHAPE_CACHE_SIZE, PixelEmbedder

    embedder = PixelEmbedder(3, 16, 4).eval()
    first = embedder._pos(16, 32, torch.device("cpu"), torch.float32).clone()
    for size in range(1, SHAPE_CACHE_SIZE + 2):
        embedder._pos(16, 16 + 16 * size, torch.device("cpu"), torch.float32)
    assert len(embedder._pos_cache) == SHAPE_CACHE_SIZE
    assert _bits(embedder._pos(16, 32, torch.device("cpu"), torch.float32)).equal(_bits(first))
    embedder.train()
    for size in range(SHAPE_CACHE_SIZE + 2):
        embedder._pos(32, 16 + 16 * size, torch.device("cpu"), torch.float32)
    assert len(embedder._pos_cache) > SHAPE_CACHE_SIZE  # training shape buckets stay resident

    model = _randomized_model()
    engine = MetalIris(model)
    sizes = [(16, 16 + 4 * n) for n in range(SHAPE_CACHE_SIZE + 2)]
    for grid in sizes:
        model._fetch_rope_img(grid, torch.device("cpu"))
        model._fetch_rope_pix(grid, torch.device("cpu"))
        model._fetch_rope_txt(grid[1], torch.device("cpu"))
        engine._rope(grid, 7)
    for cache in (model._rope_img, model._rope_pix, model._rope_txt, engine._ropes):
        assert len(cache) == SHAPE_CACHE_SIZE
    rebuilt = engine._rope(sizes[0], 7)[0]
    assert _bits(rebuilt.cis).equal(_bits(MetalIris(model)._rope(sizes[0], 7)[0].cis))


def test_loading_stops_between_tensors_without_a_partial_model(tmp_path):
    cfg = _save_checkpoint(_randomized_model(), tmp_path)
    seen = []

    def stop(after=5):
        seen.append(1)
        if len(seen) > after:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        load_dit(tmp_path, cfg, torch.device("cpu"), raise_if_cancelled=stop)
    assert len(seen) == 6
    model = load_dit(tmp_path, cfg, torch.device("cpu"), raise_if_cancelled=lambda: None)
    assert not any(p.is_meta for p in model.parameters())


@requires_mps
@pytest.mark.parametrize("final_block_text", ["keep", "drop"])
def test_metal_iris_bf16_turbo_matches_upstream_autocast(tmp_path, final_block_text):
    """Unified MetalIris in BF16 (Turbo's production path) vs upstream BF16 autocast."""
    from dataclasses import replace

    cfg = replace(RELEASED_TOPOLOGY, final_block_text=final_block_text)
    torch.manual_seed(5)
    model = IrisDiT(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, tmp_path / "model.safetensors")
    x, t, states, mask = _inputs(batch=1)
    with torch.no_grad():
        exact = model(x, t, states, y_mask=mask).x
        gpu = [x.to("mps"), t.to("mps"), states.to("mps")]
        upstream = model.to("mps")
        with torch.autocast("mps", dtype=torch.bfloat16):
            reference = upstream(*gpu, y_mask=mask.to("mps")).x.float().cpu()
        dit = load_dit(tmp_path, Config(model=cfg), torch.device("mps"), dtype=torch.bfloat16)
        engine = MetalIris(dit, attention_dtype=torch.bfloat16)
        assert (engine.dtype, engine.pixel_dtype, engine.text_dtype, engine.attention_dtype) == (
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
        )
        actual = engine(gpu[0], gpu[1], engine.encode_text(states, mask)).cpu()
    reference_error = _relative_error(reference, exact)
    assert torch.isfinite(actual).all()
    assert 0 < reference_error < 0.05
    assert _relative_error(actual, exact) < 1.2 * reference_error


@requires_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [7, 8])
def test_silu_mul_inplace_is_bitwise_exact_including_6826_width(dtype, tokens):
    # Exhaustive check across all 65,536 16-bit patterns paired with random b.
    u16 = torch.arange(65536, dtype=torch.int32).to(torch.int16).to("mps")
    a_all = u16.view(dtype).clone()
    gen = torch.Generator().manual_seed(11)
    b_all = (torch.randn(65536, generator=gen) * 2).to("mps", dtype)
    with torch.no_grad():
        expected_all = torch.nn.functional.silu(a_all) * b_all
        actual_all = silu_mul_(a_all, b_all)
    assert actual_all is a_all
    assert _bits(actual_all).equal(_bits(expected_all))

    # Iris-3B SwiGLU hidden width 6826 (2 mod 4) with both odd and even token counts.
    a = (torch.randn(1, tokens, 6826, generator=gen) * 2).to("mps", dtype)
    b = (torch.randn(1, tokens, 6826, generator=gen) * 2).to("mps", dtype)
    with torch.no_grad():
        expected = torch.nn.functional.silu(a) * b
        ptr = a.data_ptr()
        actual = silu_mul_(a, b)
    assert actual is a and actual.data_ptr() == ptr
    assert _bits(actual).equal(_bits(expected))


@requires_mps
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("attn_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("batch", "offset"), [(1, 0), (2, 13)])
def test_gated_attn_transpose_inplace_is_bitwise_exact(gate_dtype, attn_dtype, batch, offset):
    gen = torch.Generator().manual_seed(batch + offset)
    heads, n_out, n_attn, head_dim = 4, 19, 37, 128
    gate = (torch.randn(batch, n_out, heads * head_dim, generator=gen) * 3).to("mps", gate_dtype)
    attn = (torch.randn(batch, heads, n_attn, head_dim, generator=gen) * 2).to("mps", attn_dtype)
    with torch.no_grad():
        expected = attn[:, :, offset : offset + n_out].transpose(1, 2).to(gate_dtype).reshape(
            batch, n_out, -1
        ) * torch.sigmoid(gate)
        actual = gated_attn_transpose_(gate, attn, token_offset=offset)
    assert actual is gate
    assert _bits(actual).equal(_bits(expected))


@pytest.mark.parametrize("adapter", ["lap_blocks2", "blocks2", "linear"])
@pytest.mark.parametrize("k", [0, 1, 19, 299, 300])
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_encode_text_pad_compaction_matches_uncompacted(adapter, k, device):
    from dataclasses import replace
    from types import SimpleNamespace

    cfg = replace(RELEASED_TOPOLOGY, text_adapter=adapter, text_len=300)
    torch.manual_seed(17)
    model = IrisDiT(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model = model.to(device).requires_grad_(False)
    gen = torch.Generator().manual_seed(23 + k)
    if adapter == "lap_blocks2":
        raw = torch.randn(1, 300, cfg.text_lap_num_layers, cfg.text_dim, generator=gen)
        mask = torch.zeros(1, 300, dtype=torch.long)
        mask[:, :k] = 1
        states = raw * mask[:, :, None, None]
    else:
        raw = torch.randn(1, 300, cfg.text_dim, generator=gen)
        mask = torch.zeros(1, 300, dtype=torch.long)
        mask[:, :k] = 1
        states = raw * mask[:, :, None]

    seen_lengths = []
    handle = model.y_embedder.register_forward_hook(
        lambda _m, inp, _out: seen_lengths.append(inp[0].shape[1])
    )
    try:
        if adapter == "linear":
            stub = SimpleNamespace(dit=model, cfg=cfg, device=torch.device(device), text_dtype=torch.float32)
            actual = MetalIris.encode_text(stub, states, mask)
            expected = model.embed_text(states.to(device), mask.to(device)).float()
        else:
            engine = MetalIris(model)
            actual = engine.encode_text(states, mask)
            expected = model.embed_text(states.to(device), mask.to(device)).float()
    finally:
        handle.remove()

    expected_len = k + 1 if 300 - k >= 2 else 300
    if device == "mps":
        expected_len = max(9, expected_len)
    assert seen_lengths == [expected_len, 300]
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_encode_text_pad_compaction_falls_back_on_nonzero_masked_states_and_handles_batches(device):
    from dataclasses import replace

    cfg = replace(RELEASED_TOPOLOGY, text_len=64)
    torch.manual_seed(29)
    model = IrisDiT(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model = model.to(device).requires_grad_(False)
    engine = MetalIris(model)
    gen = torch.Generator().manual_seed(31)

    # Non-zero masked state must bypass compaction and evaluate all tokens.
    states = torch.randn(1, 64, cfg.text_lap_num_layers, cfg.text_dim, generator=gen)
    mask = torch.zeros(1, 64, dtype=torch.long)
    mask[:, :10] = 1
    masked_states = states * mask[:, :, None, None]
    masked_states[:, 25] = 0.5  # non-zero pad token

    seen = []
    handle = model.y_embedder.register_forward_hook(lambda _m, inp, _out: seen.append(inp[0].shape[1]))
    try:
        actual = engine.encode_text(masked_states, mask)
        expected = model.embed_text(masked_states.to(device), mask.to(device)).float()
        assert seen == [64, 64]
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-4, atol=1e-5)

        # Batch of 2 with different prefix lengths (5 and 19) compacts to max_k + 1 = 20.
        seen.clear()
        b_states = torch.randn(2, 64, cfg.text_lap_num_layers, cfg.text_dim, generator=gen)
        b_mask = torch.zeros(2, 64, dtype=torch.long)
        b_mask[0, :5] = 1
        b_mask[1, :19] = 1
        b_states = b_states * b_mask[:, :, None, None]
        actual_b = engine.encode_text(b_states, b_mask)
        expected_b = model.embed_text(b_states.to(device), b_mask.to(device)).float()
        assert seen == [20, 64]
        torch.testing.assert_close(actual_b.cpu(), expected_b.cpu(), rtol=1e-4, atol=1e-5)
    finally:
        handle.remove()


@requires_mps
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("abs_pos_embed", [True, False])
def test_pixel_embed_norm_matches_reference(channels, abs_pos_embed):
    from iris3b.nn.embeddings import PixelEmbedder

    torch.manual_seed(3)
    embedder = PixelEmbedder(channels, 16, patch_size=4, abs_pos_embed=abs_pos_embed).eval()
    embedder.proj.to(torch.bfloat16)
    embedder = embedder.to("mps")
    weight = (torch.rand(16, device="mps") + 0.5).contiguous()
    x = torch.randn(2, channels, 16, 20, device="mps")
    with torch.no_grad():
        act_pixels, act_h = pixel_embed_norm(x, embedder, weight, 1e-6, torch.bfloat16)
        assert not embedder._pos_cache  # separable 1D tables never allocate the 2D table
        ref_pixels = embedder(x.to(torch.bfloat16))
        ref_h = pixel_rms_norm(ref_pixels, weight, 1e-6)
    torch.testing.assert_close(act_pixels.float(), ref_pixels.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(act_h.float(), ref_h.float(), rtol=1e-2, atol=1e-2)


@requires_mps
@pytest.mark.parametrize(("height", "width"), [(16, 16), (64, 64), (16, 24), (24, 16), (12, 28)])
def test_pixel_embed_norm_separable_1d_pos_is_bitwise_2d(height, width):
    from iris3b.nn.embeddings import PixelEmbedder

    embedder = PixelEmbedder(3, 16, patch_size=4, abs_pos_embed=True).eval()
    embedder.proj.to(torch.bfloat16)
    embedder = embedder.to("mps")
    pos_w = _pixel_pos_1d(width, "mps")
    pos_h = _pixel_pos_1d(height, "mps")
    reconstructed = torch.cat(
        [pos_w[None, :, :].expand(height, -1, -1), pos_h[:, None, :].expand(-1, width, -1)], dim=-1
    )
    table_2d = embedder._pos(height, width, torch.device("mps"), torch.bfloat16)
    assert _bits(reconstructed).equal(_bits(table_2d))

    # Also verify pixel_embed_norm output matches exact BF16 proj + 2D table bit-for-bit.
    torch.manual_seed(height + width)
    x = torch.randn(1, 3, height, width, device="mps")
    weight = (torch.rand(16, device="mps") + 0.5).contiguous()
    with torch.no_grad():
        act_pixels, act_h = pixel_embed_norm(x, embedder, weight, 1e-6, torch.bfloat16)
        inp = x.to(torch.bfloat16).permute(0, 2, 3, 1).float()
        w = embedder.proj.weight.float()
        b = embedder.proj.bias.float()
        # Same per-channel accumulation order as kernel: bias + sum_c inp[c] * w[oc, c]
        proj = torch.empty((1, height, width, 16), device="mps", dtype=torch.bfloat16)
        for oc in range(16):
            s = torch.full((1, height, width), b[oc].item(), device="mps", dtype=torch.float32)
            for c in range(3):
                s = s + inp[..., c] * w[oc, c]
            proj[..., oc] = s.to(torch.bfloat16)
        expected = (proj.float() + table_2d.float()).to(torch.bfloat16)
        hp, wp = height // 4, width // 4
        expected = expected.reshape(1, hp, 4, wp, 4, 16).permute(0, 1, 3, 2, 4, 5).reshape(hp * wp, 16, 16)
    assert _bits(act_pixels).equal(_bits(expected))
    assert _bits(act_h).equal(_bits(pixel_rms_norm(expected, weight, 1e-6)))


@requires_mps
def test_pixel_mlp_reuses_out_buffer_in_place():
    gen = torch.Generator().manual_seed(41)
    bf16 = torch.bfloat16
    pixels = torch.randn(4, 16, 16, generator=gen).to("mps", bf16)
    branch = torch.randn(4, 16, 16, generator=gen).to("mps", bf16)
    mods = (torch.randn(4, 16, 64, generator=gen) * 0.3).to("mps", bf16)
    norm_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    next_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    fc1 = torch.nn.Linear(16, 64).to("mps", bf16)
    fc2 = torch.nn.Linear(64, 16).to("mps", bf16)

    p_alloc = pixels.clone()
    h_alloc = pixel_mlp_(p_alloc, branch, mods, norm_w, fc1, fc2, next_w, 1e-6)
    p_reuse = pixels.clone()
    buf = torch.empty_like(pixels)
    ptr = buf.data_ptr()
    h_reuse = pixel_mlp_(p_reuse, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=buf)
    assert h_reuse is buf and h_reuse.data_ptr() == ptr
    assert _bits(p_reuse).equal(_bits(p_alloc))
    assert _bits(h_reuse).equal(_bits(h_alloc))
    with pytest.raises(ValueError, match="distinct"):
        pixel_mlp_(p_reuse, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=p_reuse)
    with pytest.raises(ValueError, match="distinct"):
        pixel_mlp_(p_reuse, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=branch)


def test_add_mod_bias_preserves_zero_batch_stride():
    core1 = torch.randn(1, 1, 24)
    expanded = core1.expand(2, -1, -1)
    bias = torch.randn(24)
    out = _add_mod_bias(expanded, bias)
    assert out.shape == (2, 1, 24) and out.stride(0) == 0
    assert _bits(out).equal(_bits(expanded + bias))
    dense = torch.randn(2, 1, 24)
    assert _bits(_add_mod_bias(dense, bias)).equal(_bits(dense + bias))


@requires_mps
def test_pixel_mlp_handles_sub_threadgroup_size_and_shared_branch():
    gen = torch.Generator().manual_seed(13)
    bf16 = torch.bfloat16
    # 16 pixels (< 256 threadgroup size!) and shared half-batch branch
    pixels = torch.randn(2, 8, 16, generator=gen).to("mps", bf16)
    branch1 = torch.randn(1, 8, 16, generator=gen).to("mps", bf16)
    mods = (torch.randn(2, 8, 64, generator=gen) * 0.3).to("mps", bf16)
    norm_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    next_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    fc1 = torch.nn.Linear(16, 64).to("mps", bf16)
    fc2 = torch.nn.Linear(64, 16).to("mps", bf16)

    p_full = pixels.clone()
    h_full = pixel_mlp_(p_full, branch1.repeat(2, 1, 1), mods, norm_w, fc1, fc2, next_w, 1e-6)
    p_shared = pixels.clone()
    h_shared = pixel_mlp_(p_shared, branch1, mods, norm_w, fc1, fc2, next_w, 1e-6)
    assert _bits(p_shared).equal(_bits(p_full))
    assert _bits(h_shared).equal(_bits(h_full))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_metal_iris_cfg_symmetry_matches_materialized_batch(device):
    model = _randomized_model()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    for part in (model.y_embedder, model.pixel_embedder, model.pixel_blocks, model.final_layer):
        for module in part.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(torch.bfloat16)
    model = model.to(device).requires_grad_(False)
    engine = MetalIris(model)
    x2, t2, states, mask = _inputs(batch=2)
    x1 = x2[:1].to(device)
    t1 = t2[:1].to(device)
    text = engine.encode_text(states, mask)
    with torch.no_grad():
        expected = engine(torch.cat([x1, x1], dim=0), torch.cat([t1, t1], dim=0), text)
        actual = engine(x1.expand(2, -1, -1, -1), t1.expand(2), text)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=2e-3, atol=2e-3)


@requires_mps
@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("width", [384, 2560, 4224])
@pytest.mark.parametrize(
    ("branch_dtype", "out_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
def test_gated_residual_norm_modulate_is_bitwise_exact(batch, width, branch_dtype, out_dtype):
    """Fused residual+post-norm+next-norm+modulate is bit-identical to sequential
    ``gated_residual_rms_norm_`` + ``rms_norm_modulate`` across contiguous, strided
    ``[text | image]`` slices, register-cached & 2-pass widths, and CFG modulation layouts."""
    gen = torch.Generator().manual_seed(batch * 1000 + width)
    n_text, n_img = 3, 5
    tokens = torch.randn(batch, n_text + n_img, width, generator=gen).to("mps")
    br_text = torch.randn(batch, n_text, width, generator=gen).to("mps", branch_dtype)
    br_img = torch.randn(batch, n_img, width, generator=gen).to("mps", branch_dtype)
    post_w = (torch.rand(width, generator=gen) + 0.5).to("mps")
    next_w = (torch.rand(width, generator=gen) + 0.5).to("mps")
    layouts = _modulation_layouts(batch, width, gen)
    # Test every modulation layout for smaller width, and chunks+expanded for wide widths.
    names = list(layouts) if width == 384 else ["chunks", "expanded"]
    for name in names:
        shift, scale, gate = layouts[name]
        # 1. Contiguous full-token tensor
        res_seq = tokens.clone()
        res_fus = tokens.clone()
        br_full = torch.cat([br_text, br_img], dim=1).contiguous()
        gated_residual_rms_norm_(res_seq, br_full, post_w, gate, 1e-6)
        out_seq = rms_norm_modulate(res_seq, next_w, shift, scale, 2e-6, out_dtype)
        out_fus = gated_residual_norm_modulate_(
            res_fus, br_full, post_w, gate, 1e-6, next_w, shift, scale, 2e-6, out_dtype
        )
        assert _bits(res_fus).equal(_bits(res_seq)), f"{name} full residual"
        assert _bits(out_fus).equal(_bits(out_seq)), f"{name} full out"

        # 2. Strided [text | image] residual slices + strided joint output buffer
        res_seq = tokens.clone()
        res_fus = tokens.clone()
        gated_residual_rms_norm_(res_seq[:, :n_text], br_text, post_w, gate, 1e-6)
        gated_residual_rms_norm_(res_seq[:, n_text:], br_img, post_w, gate, 1e-6)
        out_seq = rms_norm_modulate(res_seq, next_w, shift, scale, 2e-6, out_dtype)

        out_fus = torch.empty((batch, n_text + n_img, width), device="mps", dtype=out_dtype)
        gated_residual_norm_modulate_(
            res_fus[:, :n_text],
            br_text,
            post_w,
            gate,
            1e-6,
            next_w,
            shift,
            scale,
            2e-6,
            out_dtype,
            out=out_fus[:, :n_text],
        )
        gated_residual_norm_modulate_(
            res_fus[:, n_text:],
            br_img,
            post_w,
            gate,
            1e-6,
            next_w,
            shift,
            scale,
            2e-6,
            out_dtype,
            out=out_fus[:, n_text:],
        )
        assert _bits(res_fus).equal(_bits(res_seq)), f"{name} strided residual"
        assert _bits(out_fus).equal(_bits(out_seq)), f"{name} strided out"


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
@pytest.mark.parametrize("batch", [1, 2])
def test_metal_iris_multi_dual_depth_matches_upstream(device, batch):
    """Exercises dual->dual, dual->single, single->single, and final image-only transitions."""
    from dataclasses import replace

    cfg = replace(RELEASED_TOPOLOGY, dual_depth=2, depth=4)
    torch.manual_seed(7)
    model = IrisDiT(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    x, t, states, mask = _inputs(batch=batch)
    with torch.no_grad():
        expected = model(x, t, states, y_mask=mask).x
        engine = MetalIris(model.to(device))
        text = engine.encode_text(states, mask)
        actual = engine(x.to(device), t.to(device), text).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_pit_out_folding_matches_unfolded_and_releases_weights(device):
    model = _randomized_model(seed=9)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    for part in (model.y_embedder, model.pixel_embedder, model.pixel_blocks, model.final_layer):
        for module in part.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(torch.bfloat16)
    model = model.to(device).requires_grad_(False)
    x, t, states, mask = _inputs(batch=1)

    engine_keep = MetalIris(model, release_folded=False)
    # Verify algebraic folding matches sequential attn.proj + expand on random input.
    gen = torch.Generator().manual_seed(12)
    z = torch.randn(1, 9, RELEASED_TOPOLOGY.pixel.attn_hidden_size, generator=gen).to(device, torch.bfloat16)
    with torch.no_grad():
        for block, (w_f, b_f) in zip(model.pixel_blocks, engine_keep._pit_out, strict=True):
            seq = block.expand(block.attn.proj(z))
            folded = torch.nn.functional.linear(z, w_f, b_f)
            torch.testing.assert_close(folded.float(), seq.float(), rtol=2e-2, atol=2e-2)
        out_keep = engine_keep(x.to(device), t.to(device), engine_keep.encode_text(states, mask))

    engine_release = MetalIris(model, release_folded=True)
    for block in model.pixel_blocks:
        assert block.attn.proj.weight is None and block.attn.proj.bias is None
        assert block.expand.weight is None and block.expand.bias is None
    with torch.no_grad():
        out_release = engine_release(x.to(device), t.to(device), engine_release.encode_text(states, mask))
    assert _bits(out_release).equal(_bits(out_keep))


@requires_mps
@pytest.mark.parametrize("out_channels", [3, 4])
@pytest.mark.parametrize(("batch", "shared_branch"), [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize(("grid", "patch"), [((3, 5), 4), ((2, 3), 16)])
@pytest.mark.parametrize("head_bias", [True, False])
def test_pixel_mlp_final_matches_reference_and_leaves_pixels_untouched(
    out_channels, batch, shared_branch, grid, patch, head_bias
):
    gen = torch.Generator().manual_seed(out_channels * 31 + batch * 7 + patch)
    bf16 = torch.bfloat16
    n_patches = grid[0] * grid[1]
    p2 = patch * patch
    pixels = torch.randn(batch * n_patches, p2, 16, generator=gen).to(bf16)
    branch1 = torch.randn(n_patches, p2, 16, generator=gen).to(bf16)
    branch = branch1 if shared_branch else torch.randn(batch * n_patches, p2, 16, generator=gen).to(bf16)
    mods = (torch.randn(batch * n_patches, p2, 64, generator=gen) * 0.3).to(bf16)
    norm_w = torch.rand(16, generator=gen) + 0.5
    final_w = torch.rand(16, generator=gen) + 0.5
    fc1 = torch.nn.Linear(16, 64).to(bf16)
    fc2 = torch.nn.Linear(64, 16).to(bf16)
    head = torch.nn.Linear(16, out_channels, bias=head_bias).to(bf16)

    expected_cpu = pixel_mlp_final(
        pixels, branch, mods, norm_w, fc1, fc2, final_w, head, 1e-6, 2e-6, batch=batch, grid=grid, patch=patch
    )
    pixels_mps = pixels.to("mps")
    pixels_before = pixels_mps.clone()
    actual_mps = pixel_mlp_final(
        pixels_mps,
        branch.to("mps"),
        mods.to("mps"),
        norm_w.to("mps"),
        fc1.to("mps"),
        fc2.to("mps"),
        final_w.to("mps"),
        head.to("mps"),
        1e-6,
        2e-6,
        batch=batch,
        grid=grid,
        patch=patch,
    )
    # Dead pixels buffer is never written back on the final PiT block.
    assert _bits(pixels_mps).equal(_bits(pixels_before))
    assert actual_mps.dtype == torch.float32 and actual_mps.is_contiguous()
    assert actual_mps.shape == (batch, out_channels, grid[0] * patch, grid[1] * patch)
    torch.testing.assert_close(actual_mps.cpu(), expected_cpu, rtol=1e-2, atol=1e-2)

    # Also verify parity against unfused pixel_mlp_ + F.linear + unpatchify on MPS.
    p_ref = pixels.to("mps")
    h_ref = pixel_mlp_(
        p_ref,
        branch.to("mps"),
        mods.to("mps"),
        norm_w.to("mps"),
        fc1.to("mps"),
        fc2.to("mps"),
        final_w.to("mps"),
        1e-6,
        next_eps=2e-6,
    )
    out_ref = torch.nn.functional.linear(
        h_ref, head.weight.to("mps"), head.bias.to("mps") if head_bias else None
    )
    out_ref = (
        out_ref.reshape(batch, grid[0], grid[1], patch, patch, out_channels)
        .permute(0, 5, 1, 3, 2, 4)
        .to(dtype=torch.float32, memory_format=torch.contiguous_format)
        .reshape(batch, out_channels, grid[0] * patch, grid[1] * patch)
    )
    torch.testing.assert_close(actual_mps, out_ref, rtol=1e-2, atol=1e-2)


@requires_mps
def test_metal_iris_depth_4_in_3_out_mps():
    """Depth task topology (in_channels=4, out_channels=3) through pixel_embed_norm + pixel_mlp_final."""
    from iris3b.downstream.depth import IrisDepth

    torch.manual_seed(19)
    depth_model = IrisDepth(RELEASED_TOPOLOGY).eval()
    with torch.no_grad():
        for param in depth_model.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    dit = depth_model.pixel
    x_rgb, t, states, mask = _inputs(batch=2, size=24)
    x4 = torch.cat([x_rgb, torch.zeros(2, 1, 24, 24)], dim=1)
    with torch.no_grad():
        expected = dit(x4, t, states, y_mask=mask).x
        for module in dit.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(torch.float16)
        for part in (dit.y_embedder, dit.pixel_embedder, dit.pixel_blocks, dit.final_layer):
            for module in part.modules():
                if isinstance(module, torch.nn.Linear):
                    module.to(torch.bfloat16)
        engine = MetalIris(dit.to("mps").requires_grad_(False))
        actual = engine(x4.to("mps"), t.to("mps"), engine.encode_text(states, mask)).cpu()
    assert actual.shape == (2, 3, 24, 24) and actual.dtype == torch.float32
    assert _relative_error(actual, expected) < 0.03
