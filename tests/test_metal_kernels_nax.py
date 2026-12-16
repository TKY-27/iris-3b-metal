"""Comprehensive correctness, bit-exactness, and boundary tests for Metal 4.0 / Apple10 NAX kernels."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from iris3b.nn.embeddings import PixelEmbedder
from iris_metal import kernels
from iris_metal.kernels import (
    _largest_divisor_le,
    _library,
    _verify_simd_width,
    flash_attn_gqa_gated,
    flash_attn_gqa_gated_,
    gated_residual_norm_modulate_,
    gated_residual_rms_norm_,
    has_nax,
    pixel_embed_norm,
    pixel_mlp_,
    pixel_mlp_final,
    qk_norm_rope_nhd,
    qk_norm_rope_pair,
    qwen_qk_norm_rope_,
    qwen_residual_rms_norm_,
    qwen_rms_norm,
    rms_norm_modulate,
    silu_mul_,
    swiglu_up_nax,
)
from iris_metal.text import _swap_halves
from iris_metal.text import rms_norm as qwen_text_rms_norm

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)


@pytest.fixture
def dispatches(monkeypatch):
    """Record actual shader launches while running the real library."""
    lib = _library()
    calls = []

    class Library:
        def __getattr__(self, name):
            shader = getattr(lib, name)

            def launch(*args, **kwargs):
                calls.append(name)
                return shader(*args, **kwargs)

            return launch

    monkeypatch.setattr(kernels, "_library", Library)
    return calls


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    raise TypeError(t.dtype)


def _qwen_rope_tables(
    length: int, head_dim: int, device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.arange(length).float()[:, None] * inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    sin = angles.sin()
    sin[:, : head_dim // 2].neg_()
    return angles.cos().to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Zero-spill 2560-wide row kernels, workspace slab aliasing, out/patch_offset
# ---------------------------------------------------------------------------
@requires_mps
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_zero_spill_2560_row_kernels_bitwise_and_workspace_slab(batch, out_dtype):
    """2560-wide specialized kernels match unfused kernels bit-for-bit and accept shared workspace slabs."""
    gen = torch.Generator().manual_seed(10 + batch)
    tokens, width = 19, 2560
    x = torch.randn(batch, tokens, width, generator=gen).to("mps")
    branch = torch.randn(batch, tokens, width, generator=gen).to("mps", torch.bfloat16)
    w1 = (torch.rand(width, generator=gen) + 0.5).to("mps")
    w2 = (torch.rand(width, generator=gen) + 0.5).to("mps")
    gate = torch.randn(batch, 1, width, generator=gen).to("mps")
    shift = torch.randn(batch, 1, width, generator=gen).to("mps")
    scale = torch.randn(batch, 1, width, generator=gen).to("mps")

    # rms_norm_modulate with explicit out from a shared workspace slab
    ref_rm = rms_norm_modulate(x, w2, shift, scale, 1e-6, out_dtype)
    elem = out_dtype.itemsize
    nbytes = batch * tokens * width * elem
    slab = torch.empty(2 * nbytes, device="mps", dtype=torch.uint8)
    out_view = slab[nbytes : 2 * nbytes].view(out_dtype).view(batch, tokens, width)
    got_rm = rms_norm_modulate(x, w2, shift, scale, 1e-6, out_dtype, out=out_view)
    assert got_rm is out_view
    assert _bits(got_rm).equal(_bits(ref_rm))

    # gated_residual_norm_modulate_ vs unfused gated_residual_rms_norm_ + rms_norm_modulate
    res_unfused = x.clone()
    gated_residual_rms_norm_(res_unfused, branch, w1, gate, 1e-6)
    out_unfused = rms_norm_modulate(res_unfused, w2, shift, scale, 1e-6, out_dtype)

    # Shared workspace storage slab holding BOTH residual (FP32) and out (out_dtype) non-overlapping!
    res_bytes = batch * tokens * width * 4
    shared = torch.empty(res_bytes + nbytes + 64, device="mps", dtype=torch.uint8)
    res_slab = shared[:res_bytes].view(torch.float32).view(batch, tokens, width)
    res_slab.copy_(x)
    out_slab = shared[res_bytes : res_bytes + nbytes].view(out_dtype).view(batch, tokens, width)
    assert res_slab.untyped_storage().data_ptr() == out_slab.untyped_storage().data_ptr()

    got = gated_residual_norm_modulate_(
        res_slab, branch, w1, gate, 1e-6, w2, shift, scale, 1e-6, out_dtype, out=out_slab
    )
    assert got is out_slab
    assert _bits(res_slab).equal(_bits(res_unfused))
    assert _bits(got).equal(_bits(out_unfused))

    # Partial byte overlap inside the same storage slab MUST be rejected
    overlap_out = shared[res_bytes - 16 : res_bytes - 16 + nbytes].view(out_dtype).view(batch, tokens, width)
    with pytest.raises(ValueError, match="distinct"):
        gated_residual_norm_modulate_(
            res_slab, branch, w1, gate, 1e-6, w2, shift, scale, 1e-6, out_dtype, out=overlap_out
        )


@requires_mps
def test_pixel_embed_norm_and_pixel_mlp_shared_workspace_slab():
    """pixel_embed_norm and pixel_mlp_ accept non-overlapping slices of one storage slab and reject overlaps."""
    gen = torch.Generator().manual_seed(7)
    embedder = PixelEmbedder(patch_size=4, in_channels=3, hidden_size=16, abs_pos_embed=True).to(
        "mps", torch.bfloat16
    )
    norm_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    x = torch.randn(2, 3, 16, 16, generator=gen).to("mps")

    ref_pix, ref_norm = pixel_embed_norm(x, embedder, norm_w, 1e-6, torch.bfloat16)
    shape = ref_pix.shape
    n = ref_pix.numel()
    slab = torch.empty(n * 3, device="mps", dtype=torch.bfloat16)
    pix_out = slab[:n].view(shape)
    norm_out = slab[n : 2 * n].view(shape)
    got_pix, got_norm = pixel_embed_norm(
        x, embedder, norm_w, 1e-6, torch.bfloat16, pixels_out=pix_out, normed_out=norm_out
    )
    assert got_pix is pix_out and got_norm is norm_out
    assert _bits(got_pix).equal(_bits(ref_pix))
    assert _bits(got_norm).equal(_bits(ref_norm))

    # Reject overlapping pixels_out / normed_out
    with pytest.raises(ValueError, match="distinct"):
        pixel_embed_norm(
            x,
            embedder,
            norm_w,
            1e-6,
            torch.bfloat16,
            pixels_out=pix_out,
            normed_out=slab[n // 2 : n // 2 + n].view(shape),
        )

    # pixel_mlp_ with pixels, branch, and out in 3 non-overlapping slices of one slab
    branch = slab[n : 2 * n].view(shape)
    out_slice = slab[2 * n : 3 * n].view(shape)
    mods = (torch.randn(*shape[:-1], 64, generator=gen) * 0.3).to("mps", torch.bfloat16)
    next_w = (torch.rand(16, generator=gen) + 0.5).to("mps")
    fc1 = torch.nn.Linear(16, 64).to("mps", torch.bfloat16)
    fc2 = torch.nn.Linear(64, 16).to("mps", torch.bfloat16)

    ref_p = pix_out.clone()
    ref_h = pixel_mlp_(ref_p, branch.clone(), mods, norm_w, fc1, fc2, next_w, 1e-6)
    got_h = pixel_mlp_(pix_out, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=out_slice)
    assert got_h is out_slice
    assert _bits(pix_out).equal(_bits(ref_p))
    assert _bits(got_h).equal(_bits(ref_h))

    with pytest.raises(ValueError, match="mods"):
        pixel_mlp_(pix_out, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=mods.flatten()[:n].view(shape))
    with pytest.raises(ValueError, match="4-aligned"):
        pixel_embed_norm(x, embedder, torch.ones(17, device="mps")[1:], 1e-6, torch.bfloat16)
    with pytest.raises(ValueError, match="distinct"):
        pixel_embed_norm(x, embedder, norm_w, 1e-6, torch.bfloat16, pixels_out=slab[1 : n + 1].view(shape))

    # Partial byte overlap with pixels must be rejected
    bad_out = slab[16 : 16 + n].view(shape)
    with pytest.raises(ValueError, match="distinct"):
        pixel_mlp_(pix_out, branch, mods, norm_w, fc1, fc2, next_w, 1e-6, out=bad_out)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_pixel_mlp_final_out_and_tiled_patch_offset(device):
    """Tiled pixel_mlp_final with out= and patch_offset= (including cross-batch tiles) matches full pass bit-for-bit."""
    gen = torch.Generator().manual_seed(13)
    batch, grid, patch = 2, (3, 4), 4
    total_patches = batch * grid[0] * grid[1]
    pixels = torch.randn(total_patches, patch * patch, 16, generator=gen).to(device, torch.bfloat16)
    branch = torch.randn(total_patches, patch * patch, 16, generator=gen).to(device, torch.bfloat16)
    mods = (torch.randn(total_patches, patch * patch, 64, generator=gen) * 0.3).to(device, torch.bfloat16)
    nw = (torch.rand(16, generator=gen) + 0.5).to(device)
    fnw = (torch.rand(16, generator=gen) + 0.5).to(device)
    fc1 = torch.nn.Linear(16, 64).to(device, torch.bfloat16)
    fc2 = torch.nn.Linear(64, 16).to(device, torch.bfloat16)
    head = torch.nn.Linear(16, 3).to(device, torch.bfloat16)

    full = pixel_mlp_final(
        pixels, branch, mods, nw, fc1, fc2, fnw, head, 1e-6, 1e-6, batch=batch, grid=grid, patch=patch
    )
    tiled_out = torch.full_like(full, float("nan"))
    # Split into 3 uneven tiles where the middle tile crosses the batch=0 -> batch=1 boundary (patch 12)
    splits = [(0, 7), (7, 17), (17, total_patches)]
    for start, end in splits:
        ret = pixel_mlp_final(
            pixels[start:end].contiguous(),
            branch[start:end].contiguous(),
            mods[start:end].contiguous(),
            nw,
            fc1,
            fc2,
            fnw,
            head,
            1e-6,
            1e-6,
            batch=batch,
            grid=grid,
            patch=patch,
            out=tiled_out,
            patch_offset=start,
        )
        assert ret is tiled_out
    assert _bits(tiled_out).equal(_bits(full))

    # Partial tile without out= must fail
    with pytest.raises(ValueError, match="explicit out"):
        pixel_mlp_final(
            pixels[:5].contiguous(),
            branch[:5].contiguous(),
            mods[:5].contiguous(),
            nw,
            fc1,
            fc2,
            fnw,
            head,
            1e-6,
            1e-6,
            batch=batch,
            grid=grid,
            patch=patch,
        )


# ---------------------------------------------------------------------------
# 2. Metal 4.0 / Apple10 NAX flash_attn_gqa_gated
# ---------------------------------------------------------------------------
@requires_mps
@pytest.mark.parametrize(
    "attn_dtype,out_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
)
@pytest.mark.parametrize(
    "batch,n_q,n_kv",
    [(1, 1, 1), (1, 17, 19), (1, 37, 32), (1, 37, 37), (2, 73, 73), (1, 135, 141), (1, 45, 73)],
)
@torch.no_grad()
def test_flash_attn_gqa_gated_trunk_single_stream(dispatches, attn_dtype, out_dtype, batch, n_q, n_kv):
    """NAX GQA-4 single-stream gated attention (including image_only N_q < N_kv) matches FP32 reference."""
    assert flash_attn_gqa_gated_ is flash_attn_gqa_gated
    gen = torch.Generator().manual_seed(100 + batch + n_q)
    h_q, h_kv, d = 20, 5, 128
    q = (torch.randn(batch, n_q, h_q, d, generator=gen) * 0.5).to("mps", attn_dtype)
    k = (torch.randn(batch, n_kv, h_kv, d, generator=gen) * 0.5).to("mps", attn_dtype)
    v = (torch.randn(batch, n_kv, h_kv * d, generator=gen) * 0.5).to("mps", attn_dtype)
    gate = torch.randn(batch, n_q, h_q * d, generator=gen).to("mps", out_dtype)

    ref_attn = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.unflatten(2, (h_kv, d)).float().transpose(1, 2),
        enable_gqa=True,
    )
    ref = ref_attn.transpose(1, 2).reshape(batch, n_q, h_q * d) * torch.sigmoid(gate.float())

    got = flash_attn_gqa_gated(q, k, v, gate_logits=gate)
    assert got is gate
    diff = (got.float() - ref).abs()
    rel_l2 = (diff.norm() / ref.norm()).item()
    tol = 6e-3 if torch.bfloat16 in (attn_dtype, out_dtype) else 1.5e-3
    assert rel_l2 < tol, f"rel_l2={rel_l2:.5f}, max_diff={diff.max().item():.5f}"
    assert diff.max().item() < (2e-2 if torch.bfloat16 in (attn_dtype, out_dtype) else 5e-3)
    if has_nax():
        assert any(name.startswith("fa_nax_20_5_gated_") for name in dispatches), dispatches


@requires_mps
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_flash_attn_gqa_gated_dual_stream_split(dispatches, batch, dtype):
    """Dual-stream split (gate_y + gate_x) with non-16-aligned n_text matches single-stream bit-for-bit."""
    gen = torch.Generator().manual_seed(200 + batch)
    n_text, n_img = 23, 54  # 23 straddles the 16-row Q-tile boundary!
    n_tot = n_text + n_img
    h_q, h_kv, d = 20, 5, 128
    q = (torch.randn(batch, n_tot, h_q, d, generator=gen) * 0.5).to("mps", dtype)
    k = (torch.randn(batch, n_tot, h_kv, d, generator=gen) * 0.5).to("mps", dtype)
    v = (torch.randn(batch, n_tot, h_kv, d, generator=gen) * 0.5).to("mps", dtype)
    gate_full = torch.randn(batch, n_tot, h_q * d, generator=gen).to("mps", dtype)
    gate_y = gate_full[:, :n_text].clone(memory_format=torch.contiguous_format)
    gate_x = gate_full[:, n_text:].clone(memory_format=torch.contiguous_format)

    expected = flash_attn_gqa_gated(q, k, v, gate_logits=gate_full)
    got_y, got_x = flash_attn_gqa_gated(q, k, v, gate_y=gate_y, gate_x=gate_x)
    assert got_y is gate_y and got_x is gate_x
    assert _bits(got_y).equal(_bits(expected[:, :n_text].contiguous()))
    assert _bits(got_x).equal(_bits(expected[:, n_text:].contiguous()))
    if has_nax():
        assert any(name.startswith("fa_nax_20_5_dual_") for name in dispatches), dispatches


@requires_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [19, 71, 263])
@torch.no_grad()
def test_flash_attn_pit_mha_ungated_and_strided_qkv_v(dispatches, dtype, n):
    """PiT MHA (H=10/10, gate=None) writes contiguous [B, N, 1280] directly and accepts strided qkv[..., 2*W:]."""
    gen = torch.Generator().manual_seed(300 + n)
    batch, heads, d = 2, 10, 128
    width = heads * d
    q = (torch.randn(batch, n, heads, d, generator=gen) * 0.5).to("mps", dtype)
    k = (torch.randn(batch, n, heads, d, generator=gen) * 0.5).to("mps", dtype)
    qkv = (torch.randn(batch, n, 3 * width, generator=gen) * 0.5).to("mps", dtype)
    v_strided = qkv[..., 2 * width :]
    assert not v_strided.is_contiguous()

    out_buf = torch.empty(batch, n, width, device="mps", dtype=dtype)
    got = flash_attn_gqa_gated(q, k, v_strided, out=out_buf)
    assert got is out_buf

    ref = (
        F.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v_strided.contiguous().unflatten(2, (heads, d)).float().transpose(1, 2),
        )
        .transpose(1, 2)
        .reshape(batch, n, width)
    )
    diff = (got.float() - ref).abs()
    rel_l2 = (diff.norm() / ref.norm()).item()
    assert rel_l2 < (6e-3 if dtype == torch.bfloat16 else 1.5e-3)
    if has_nax():
        assert any(name.startswith("fa_nax_10_10_ungated_v3_") for name in dispatches), dispatches


@requires_mps
@torch.no_grad()
def test_flash_attn_materializes_expanded_values(dispatches):
    gen = torch.Generator().manual_seed(345)
    q, k = torch.randn(2, 1, 35, 10, 128, generator=gen).to("mps", torch.bfloat16).unbind()
    v = torch.randn(1, 1, 1280, generator=gen).to("mps", q.dtype).expand(1, 35, -1)
    assert v.stride(1) == 0
    expected = flash_attn_gqa_gated(q, k, v.contiguous())
    actual = flash_attn_gqa_gated(q, k, v)
    assert _bits(actual).equal(_bits(expected))
    if has_nax():
        assert sum(name.startswith("fa_nax_") for name in dispatches) == 2


@requires_mps
@pytest.mark.parametrize("scale", [0.0, -0.1, float("nan"), float("inf")])
@torch.no_grad()
def test_flash_attn_unsupported_scales_use_sdpa(dispatches, scale):
    gen = torch.Generator().manual_seed(351)
    q, k, v = torch.randn(3, 1, 17, 10, 128, generator=gen).to("mps", torch.float16).unbind()
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    )
    actual = flash_attn_gqa_gated(q, k, v, scale=scale)
    assert not dispatches
    torch.testing.assert_close(actual, expected.transpose(1, 2).flatten(2), atol=0, rtol=0, equal_nan=True)


@requires_mps
@torch.no_grad()
def test_non_nax_attention_copies_directly_from_sdpa(monkeypatch):
    monkeypatch.setattr(kernels, "has_nax", lambda: False)
    gen = torch.Generator().manual_seed(364)
    q, k, v = torch.randn(3, 2, 19, 10, 128, generator=gen).to("mps", torch.float16).unbind()
    sdpa = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    expected = sdpa.transpose(1, 2).flatten(2).bfloat16()
    out = torch.empty_like(expected)
    monkeypatch.setattr(F, "scaled_dot_product_attention", lambda *args, **kwargs: sdpa)
    copies = []
    original = torch.Tensor.copy_

    def copy(dst, src, *args, **kwargs):
        copies.append((dst.data_ptr(), src.data_ptr(), src.stride()))
        return original(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    assert flash_attn_gqa_gated(q, k, v, out=out) is out
    assert copies == [(out.data_ptr(), sdpa.data_ptr(), sdpa.transpose(1, 2).stride())]
    assert _bits(out).equal(_bits(expected))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_flash_attn_gqa_gated_fallback_arbitrary_shapes(device):
    """CPU and non-NAX shapes (H_q=2, H_kv=1; D=64; FP32) fall back cleanly in all 3 epilogue modes."""
    gen = torch.Generator().manual_seed(400)
    batch, n_text, n_img, h_q, h_kv, d = 2, 5, 7, 2, 1, 64
    n = n_text + n_img
    q = torch.randn(batch, n, h_q, d, generator=gen).to(device)
    k = torch.randn(batch, n, h_kv, d, generator=gen).to(device)
    v = torch.randn(batch, n, h_kv * d, generator=gen).to(device)

    ref_attn = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.unflatten(2, (h_kv, d)).transpose(1, 2), enable_gqa=True
        )
        .transpose(1, 2)
        .reshape(batch, n, h_q * d)
    )
    got_ungated = flash_attn_gqa_gated(q, k, v)
    torch.testing.assert_close(got_ungated, ref_attn, rtol=1e-5, atol=1e-5)

    gate = torch.randn(batch, n, h_q * d, generator=gen).to(device)
    gy, gx = gate[:, :n_text].contiguous(), gate[:, n_text:].contiguous()
    expected_gated = ref_attn * torch.sigmoid(gate)
    got_single = flash_attn_gqa_gated(q, k, v, gate_logits=gate)
    torch.testing.assert_close(got_single, expected_gated, rtol=1e-5, atol=1e-5)

    got_y, got_x = flash_attn_gqa_gated(q, k, v, gate_y=gy, gate_x=gx)
    torch.testing.assert_close(got_y, expected_gated[:, :n_text], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_x, expected_gated[:, n_text:], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. qk_norm_rope_nhd & qk_norm_rope_pair
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_qk_pair_rejects_overlapping_outputs(device):
    x = torch.zeros(1, 2, 256, device=device)
    gain = torch.ones(128, device=device)
    cis = torch.ones(2, 64, 2, device=device)
    slab = torch.empty(1, 3, 1, 128, device=device)
    with pytest.raises(ValueError, match="q_out and k_out must not overlap"):
        qk_norm_rope_pair(x, gain, gain, cis, 1e-6, 1e-6, 1, 1, q_out=slab[:, :2], k_out=slab[:, 1:])


@requires_mps
@pytest.mark.parametrize("batch,n", [(0, 4), (1, 0)])
@torch.no_grad()
def test_empty_inputs_skip_metal_dispatch(dispatches, batch, n):
    x = torch.empty(batch, n, 2560, device="mps", dtype=torch.float16)
    gain = torch.ones(128, device="mps")
    cis = torch.ones(n, 64, 2, device="mps")
    q, k = qk_norm_rope_pair(x, gain, gain, cis, 1e-6, 1e-6, 10, 10)
    assert q.shape == k.shape == (batch, n, 10, 128)
    gate = torch.empty(batch, n, 1280, device="mps", dtype=q.dtype)
    assert kernels.gated_attn_transpose_(gate, q.transpose(1, 2)) is None
    assert flash_attn_gqa_gated(q, k, k, gate) is gate
    assert not dispatches


def test_largest_divisor_le():
    assert _largest_divisor_le(20, 8) == 5
    assert _largest_divisor_le(10, 8) == 5
    assert _largest_divisor_le(5, 8) == 5
    assert _largest_divisor_le(16, 8) == 8
    assert _largest_divisor_le(7, 8) == 7
    assert _largest_divisor_le(1, 8) == 1


@requires_mps
@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("q_heads,k_heads", [(10, 10), (20, 5)])
@pytest.mark.parametrize(
    "in_dtype,out_dtype", [(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float16)]
)
def test_qk_norm_rope_pair_matches_separate_bitwise(batch, q_heads, k_heads, in_dtype, out_dtype):
    """Fused qk_norm_rope_pair matches two qk_norm_rope_nhd calls bit-for-bit."""
    gen = torch.Generator().manual_seed(500 + batch + q_heads)
    tokens = 29
    total_cols = (q_heads + k_heads + k_heads) * 128
    qkv = torch.randn(batch, tokens, total_cols, generator=gen).to("mps", in_dtype)
    qw = (torch.rand(128, generator=gen) + 0.5).to("mps")
    kw = (torch.rand(128, generator=gen) + 0.5).to("mps")
    cis = torch.randn(tokens + 8, 64, 2, generator=gen).to("mps")

    q_ref = qk_norm_rope_nhd(qkv, qw, cis, 1e-6, q_heads, cis_offset=3, out_dtype=out_dtype)
    k_ref = qk_norm_rope_nhd(
        qkv, kw, cis, 2e-6, k_heads, col_offset=q_heads * 128, cis_offset=3, out_dtype=out_dtype
    )
    q_got, k_got = qk_norm_rope_pair(
        qkv, qw, kw, cis, 1e-6, 2e-6, q_heads, k_heads, cis_offset=3, out_dtype=out_dtype
    )
    assert _bits(q_got).equal(_bits(q_ref))
    assert _bits(k_got).equal(_bits(k_ref))


@requires_mps
def test_qk_norm_rope_nhd_2aligned_fallback():
    """2-aligned (non-4-aligned) col_offset falls back cleanly to the v2 kernel."""
    gen = torch.Generator().manual_seed(555)
    x = torch.randn(2, 7, 258, generator=gen).to("mps", torch.bfloat16)
    w = (torch.rand(128, generator=gen) + 0.5).to("mps")
    cis = torch.randn(7, 64, 2, generator=gen).to("mps")
    got = qk_norm_rope_nhd(x, w, cis, 1e-6, 2, col_offset=2)
    ref = qk_norm_rope_nhd(x[..., 2:258].contiguous(), w, cis, 1e-6, 2)
    torch.testing.assert_close(got.float(), ref.float(), rtol=1e-2, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Exhaustive 65,536 BF16 sweeps for branchless GELU and ILP=2 silu_mul_
# ---------------------------------------------------------------------------
@requires_mps
@torch.no_grad()
def test_exhaustive_65536_bf16_branchless_gelu_and_silu_mul():
    """Verify 0 mismatches across ALL 65,536 BF16 bit patterns (incl. -0.0, +0.0, NaN, +-Inf, subnormals)."""
    all_bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    inp_bf = all_bits.view(torch.bfloat16).to("mps")
    inp_f = all_bits.view(torch.bfloat16).float()
    is_nan = torch.isnan(inp_f)

    # 1) Branchless GELU sweep inside a tiny test kernel calling the exact same formula as kernels.py
    probe = torch.mps.compile_shader(
        r"""
        #include <c10/metal/special_math.h>
        #include <metal_stdlib>
        using namespace metal;
        inline float round_bf16(float x) { return float(bfloat(x)); }
        inline float ref_gelu_bf16(float a) {
          if (a >= 5.0f) return a;
          if (a <= -10.0f && isfinite(a)) return -0.0f;
          return round_bf16(0.5f * a * (1.0f + c10::metal::erf(a * M_SQRT1_2_F)));
        }
        inline float bl_gelu_bf16(float a) {
          const float x = a * M_SQRT1_2_F;
          const float t = abs(x);
          const float s = x * x;
          float r1 = fma(-1.72853470e-5f, t, 3.83197126e-4f);
          const float u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
          r1 = fma(r1, s, u);
          r1 = fma(r1, t, -1.06777877e-1f);
          r1 = fma(r1, t, -6.34846687e-1f);
          r1 = fma(r1, t, -1.28717512e-1f);
          r1 = fma(r1, t, -t);
          r1 = copysign(1.0f - exp(r1), x);
          float r2 = -5.96761703e-4f;
          r2 = fma(r2, s, 4.99119423e-3f);
          r2 = fma(r2, s, -2.67681349e-2f);
          r2 = fma(r2, s, 1.12819925e-1f);
          r2 = fma(r2, s, -3.76125336e-1f);
          r2 = fma(r2, s, 1.28379166e-1f);
          r2 = fma(r2, x, x);
          const float erfx = select(r2, r1, t > 0.927734375f);
          float g = round_bf16(0.5f * a * (1.0f + erfx));
          g = select(g, -0.0f, (a <= -10.0f) && isfinite(a));
          g = select(g, a, a >= 5.0f);
          return g;
        }
        kernel void sweep_gelu(device const bfloat* inp [[buffer(0)]], device bfloat* oref [[buffer(1)]], device bfloat* obl [[buffer(2)]], uint i [[thread_position_in_grid]]) {
          const float a = float(inp[i]);
          oref[i] = bfloat(ref_gelu_bf16(a));
          obl[i] = bfloat(bl_gelu_bf16(a));
        }
        """
    )
    o_ref = torch.empty_like(inp_bf)
    o_bl = torch.empty_like(inp_bf)
    probe.sweep_gelu(inp_bf, o_ref, o_bl, threads=65536, group_size=256)
    torch.mps.synchronize()
    rc, bc = o_ref.cpu().view(torch.int16), o_bl.cpu().view(torch.int16)
    assert torch.isnan(bc.view(torch.bfloat16).float())[is_nan].all()
    assert ((rc != bc) & ~is_nan).sum().item() == 0

    # 2) silu_mul_ ILP=2 exhaustive 65,536 BF16 sweep + odd-vec4 tail + numel%4==2 tail
    ones = torch.ones_like(inp_bf)
    got_silu = silu_mul_(inp_bf.clone(), ones)
    ref_silu = (F.silu(inp_bf.float()).to(torch.bfloat16).float() * ones.float()).to(torch.bfloat16)
    got_c, ref_c = got_silu.cpu().view(torch.int16), ref_silu.cpu().view(torch.int16)
    assert torch.isnan(got_c.view(torch.bfloat16).float())[is_nan].all()
    # Compare non-NaN non-subnormal (MPS flushes FP32 subnormals to zero in float(bfloat))
    subnormal = (inp_f.abs() > 0) & (inp_f.abs() < 1.17549435e-38)
    assert ((got_c != ref_c) & ~is_nan & ~subnormal).sum().item() == 0

    # Odd vec4 count (n_vec4 = 5 -> 2 full ILP pairs + 1 tail vec4) and vec2 fallback (numel = 6)
    for n_el in (20, 6):
        a = torch.randn(n_el, device="mps", dtype=torch.bfloat16)
        b = torch.randn(n_el, device="mps", dtype=torch.bfloat16)
        ref = F.silu(a) * b
        got = silu_mul_(a.clone(), b)
        assert _bits(got).equal(_bits(ref))


# ---------------------------------------------------------------------------
# 5. Qwen3-VL Fused Metal Kernels
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
@pytest.mark.parametrize("width", [2560, 128, 64, 100])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_qwen_rms_norm_and_residual(device, width, dtype):
    """qwen_rms_norm and qwen_residual_rms_norm_ match text.py:42-44 across 2560, 128, and arbitrary widths."""
    gen = torch.Generator().manual_seed(600 + width)
    x = torch.randn(2, 17, width, generator=gen).to(device, dtype)
    branch = torch.randn(2, 17, width, generator=gen).to(device, dtype)
    w = (torch.rand(width, generator=gen) + 0.5).to(device, dtype)

    ref = qwen_text_rms_norm(x, w, 1e-6)
    got = qwen_rms_norm(x, w, 1e-6)
    # FP32 mean reduction order can differ by <=1 ULP in FP32 (at most 1 BF16/FP16 ULP on rare ties)
    torch.testing.assert_close(
        got.float(), ref.float(), rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-4
    )

    # Explicit out from shared workspace slab
    slab = torch.empty(x.numel() * 2, device=device, dtype=dtype)
    h_in = slab[: x.numel()].view_as(x)
    h_in.copy_(x)
    out_slab = slab[x.numel() :].view_as(x)
    got_res_out = qwen_residual_rms_norm_(h_in, branch, w, 1e-6, out=out_slab)
    assert got_res_out is out_slab

    h_expected = x + branch
    assert _bits(h_in).equal(_bits(h_expected))
    expected_norm = qwen_rms_norm(h_expected, w, 1e-6)
    assert _bits(got_res_out).equal(_bits(expected_norm))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_qwen_qk_norm_rope_exact(device, batch, head_dim, dtype):
    """qwen_qk_norm_rope_ matches qwen_rms_norm + text.py Neox split-half RoPE bit-for-bit."""
    gen = torch.Generator().manual_seed(700 + batch + head_dim)
    tokens, h_q, h_kv = 25, 16, 4
    q = torch.randn(batch, tokens, h_q, head_dim, generator=gen).to(device, dtype)
    k = torch.randn(batch, tokens, h_kv, head_dim, generator=gen).to(device, dtype)
    qw = (torch.rand(head_dim, generator=gen) + 0.5).to(device, dtype)
    kw = (torch.rand(head_dim, generator=gen) + 0.5).to(device, dtype)
    cos, sin = _qwen_rope_tables(tokens, head_dim, device, dtype)

    # Exact reference using qwen_rms_norm + separate BF16/FP16 rotary products (text.py:243-246)
    qn = qwen_rms_norm(q, qw, 1e-6).transpose(1, 2)
    kn = qwen_rms_norm(k, kw, 1e-6).transpose(1, 2)
    q_ref = (qn * cos + _swap_halves(qn) * sin).transpose(1, 2).contiguous()
    k_ref = (kn * cos + _swap_halves(kn) * sin).transpose(1, 2).contiguous()

    q_got, k_got = q.clone(), k.clone()
    ret_q, ret_k = qwen_qk_norm_rope_(q_got, k_got, qw, kw, cos, sin, 1e-6)
    assert ret_q is q_got and ret_k is k_got
    if head_dim == 128 or device == "cpu":
        # head_dim == 128 shares exact single-SIMD reduction order with qwen_rms_norm -> 100% bitwise!
        assert _bits(q_got).equal(_bits(q_ref))
        assert _bits(k_got).equal(_bits(k_ref))
    else:
        torch.testing.assert_close(q_got.float(), q_ref.float(), rtol=1e-2, atol=1e-4)
        torch.testing.assert_close(k_got.float(), k_ref.float(), rtol=1e-2, atol=1e-4)

    # Also verify close parity vs text.py's PyTorch rms_norm end-to-end
    q_txt = qwen_text_rms_norm(q, qw, 1e-6).transpose(1, 2)
    q_txt = (q_txt * cos + _swap_halves(q_txt) * sin).transpose(1, 2).contiguous()
    torch.testing.assert_close(
        q_got.float(), q_txt.float(), rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-4
    )


# ---------------------------------------------------------------------------
# 6. NAX Dual-GEMM Fused SwiGLU
# ---------------------------------------------------------------------------
@requires_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 137, 77, 199), (2, 70, 256, 300)])
@torch.no_grad()
def test_swiglu_up_nax_correctness_and_boundaries(dispatches, dtype, shape):
    """swiglu_up_nax handles interior + non-multiple-of-64/32 boundary tiles and explicit out=."""
    batch, tokens, k_in, n_out = shape
    gen = torch.Generator().manual_seed(800 + tokens + n_out)
    x = (torch.randn(batch, tokens, k_in, generator=gen) * 0.3).to("mps", dtype)
    w1 = (torch.randn(n_out, k_in, generator=gen) * 0.1).to("mps", dtype)
    w3 = (torch.randn(n_out, k_in, generator=gen) * 0.1).to("mps", dtype)

    ref = silu_mul_(F.linear(x, w1), F.linear(x, w3))
    out_buf = torch.empty(batch, tokens, n_out, device="mps", dtype=dtype)
    got = swiglu_up_nax(x, w1, w3, out=out_buf)
    assert got is out_buf
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)

    # Bias fallback
    b1 = torch.randn(n_out, generator=gen).to("mps", dtype)
    b3 = torch.randn(n_out, generator=gen).to("mps", dtype)
    got_b = swiglu_up_nax(x, w1, w3, b1=b1, b3=b3)
    ref_b = silu_mul_(F.linear(x, w1, b1), F.linear(x, w3, b3))
    assert _bits(got_b).equal(_bits(ref_b))
    if has_nax() and k_in % 32 == 0:
        assert any(name.startswith("swiglu_up_nax_") for name in dispatches), dispatches


@requires_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m_rows", [1, 8, 20, 32, 40, 48, 49, 64])
@torch.no_grad()
def test_swiglu_up_nax_small_m_fast_path_bitwise(dispatches, dtype, m_rows):
    """Small-M 32x64x32 (M<=48) and crossover 64x64x32 (M>48) NAX SwiGLU match F.linear + silu_mul_ bitwise."""
    gen = torch.Generator().manual_seed(850 + m_rows)
    k_in, n_out = 256, 199
    x = (torch.randn(m_rows, k_in, generator=gen) * 0.3).to("mps", dtype)
    w1 = (torch.randn(n_out, k_in, generator=gen) * 0.1).to("mps", dtype)
    w3 = (torch.randn(n_out, k_in, generator=gen) * 0.1).to("mps", dtype)

    ref = silu_mul_(F.linear(x, w1), F.linear(x, w3))
    got = swiglu_up_nax(x, w1, w3)
    assert _bits(got).equal(_bits(ref))
    if has_nax():
        prefix = "swiglu_up_nax_32x64_" if m_rows <= 48 else "swiglu_up_nax_" + kernels._SHORT_TYPES[dtype]
        assert any(name.startswith(prefix) for name in dispatches), dispatches


@requires_mps
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_non_nax_swiglu_projects_into_workspace(monkeypatch, bias, dtype):
    monkeypatch.setattr(kernels, "has_nax", lambda: False)
    gen = torch.Generator().manual_seed(899)
    x = torch.randn(2, 17, 128, generator=gen).to("mps", dtype)
    w1, w3 = torch.randn(2, 192, 128, generator=gen).to("mps", dtype).unbind()
    b1, b3 = torch.randn(2, 192, generator=gen).to("mps", dtype).unbind() if bias else (None, None)
    expected = silu_mul_(F.linear(x, w1, b1), F.linear(x, w3, b3))
    out = torch.empty_like(expected)
    targets = []
    project = torch.addmm if bias else torch.mm

    def record(*args, **kwargs):
        targets.append(kwargs["out"].data_ptr())
        return project(*args, **kwargs)

    monkeypatch.setattr(torch, "addmm" if bias else "mm", record)
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *args: pytest.fail("unexpected workspace copy"))
    assert swiglu_up_nax(x, w1, w3, b1=b1, b3=b3, out=out) is out
    assert targets == [out.data_ptr()]
    assert _bits(out).equal(_bits(expected))


def test_swiglu_up_nax_cpu_fallback():
    gen = torch.Generator().manual_seed(900)
    x = torch.randn(2, 11, 32, generator=gen)
    w1 = torch.randn(48, 32, generator=gen)
    w3 = torch.randn(48, 32, generator=gen)
    got = swiglu_up_nax(x, w1, w3)
    ref = F.silu(F.linear(x, w1)) * F.linear(x, w3)
    torch.testing.assert_close(got, ref)


@torch.no_grad()
def test_swiglu_output_does_not_clobber_unread_bias():
    gen = torch.Generator().manual_seed(901)
    x = torch.randn(3, 32, generator=gen)
    w1, w3 = torch.randn(2, 48, 32, generator=gen).unbind()
    out = torch.randn(3, 48, generator=gen)
    bias = out[0]
    expected = F.silu(F.linear(x, w1)) * F.linear(x, w3, bias)
    assert swiglu_up_nax(x, w1, w3, b3=bias, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_mps
def test_has_nax_and_library_loads():
    lib = _library()
    assert lib is not None
    assert isinstance(has_nax(), bool)
    assert _verify_simd_width(lib) == 32


@requires_mps
@pytest.mark.parametrize("bad_width", [16, 64])
def test_verify_simd_width_rejects_non_32(bad_width):
    class _FakeLib:
        def iris_simd_width(self, buf, *, threads, group_size):
            assert threads == 1 and group_size == 1
            buf.fill_(bad_width)

    with pytest.raises(RuntimeError, match="require SIMD width 32"):
        _verify_simd_width(_FakeLib())
