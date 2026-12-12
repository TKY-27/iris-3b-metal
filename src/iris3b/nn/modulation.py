"""AdaLN modulation helpers and their exact fused MPS tails."""

from functools import cache

import torch
from torch import nn

from iris3b.nn.norms import RMSNorm


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


def norm_modulate(norm: nn.Module, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``modulate(norm(x), shift, scale)``, fused on MPS without autograd."""
    if _fusable(norm, x, shift, scale):
        name = "norm_modulate_float" if x.dtype == torch.float32 else "norm_modulate_bfloat"
        return _fused(name, norm, x, _rows(scale, x), _rows(shift, x))
    return modulate(norm(x), shift, scale)


def norm_modulate_operand(
    norm: nn.Module,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    operand=None,
) -> torch.Tensor:
    """``autocast_operand(norm_modulate(norm, x, shift, scale))`` writing BF16 directly on MPS."""
    from iris3b.nn.mlp import autocast_operand

    cast = autocast_operand if operand is None else operand
    if (
        cast is autocast_operand
        and torch.is_autocast_enabled("mps")
        and torch.get_autocast_dtype("mps") == torch.bfloat16
        and _fusable(norm, x, shift, scale)
    ):
        name = "norm_modulate_float_bf16" if x.dtype == torch.float32 else "norm_modulate_bfloat_bf16"
        return _fused_out(name, norm, x, _rows(scale, x), _rows(shift, x), out_dtype=torch.bfloat16)
    return cast(norm_modulate(norm, x, shift, scale))


def gated_norm_residual(
    residual: torch.Tensor,
    gate: torch.Tensor,
    norm: nn.Module,
    branch: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """``residual + gate * norm(branch)``, fused on MPS without autograd."""
    if (
        residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.shape == branch.shape
        and _fusable(norm, residual, gate)
        and _fusable(norm, branch, gate)
    ):
        if inplace:
            return _fused_out(
                "gated_norm_residual", norm, branch, _rows(gate, branch), residual, out=residual
            )
        return _fused("gated_norm_residual", norm, branch, _rows(gate, branch), residual)
    return residual + gate * norm(branch)


def modulated_residual(
    residual: torch.Tensor,
    branch: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """``residual + modulate(branch, shift, scale)``, fused for BF16 inference."""
    if (
        _elementwise(residual, branch)
        and shift.stride() == scale.stride()
        and _row_views(residual, shift, scale)
    ):
        width4, stride4 = residual.shape[-1] // 4, scale.stride(-2) // 4
        if inplace:
            n4 = residual.numel() // 4
            _library().modulated_residual(
                residual,
                residual,
                branch,
                scale,
                shift,
                width4,
                stride4,
                threads=[n4],
                group_size=[min(256, n4)],
            )
            return residual
        return _elementwise_out("modulated_residual", residual, branch, scale, shift, width4, stride4)
    return residual + modulate(branch, shift, scale)


def norm_operand(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``norm(x)`` as a BF16-autocast Linear operand."""
    if (
        isinstance(norm, RMSNorm)
        and torch.is_autocast_enabled("mps")
        and torch.get_autocast_dtype("mps") == torch.bfloat16
        and _elementwise(x)
        and norm.weight.dtype == torch.float32
        and norm.weight.shape == (x.shape[-1],)
        and _aligned(norm.weight)
    ):
        return _elementwise_out(
            "norm_operand", x, _mean_sq(x), norm.weight, x.shape[-1] // 4, float(norm.eps)
        )
    return norm(x)


def qk_norm_rope_operand(
    x: torch.Tensor,
    norm: nn.Module,
    freqs_cis: torch.Tensor,
    heads: int,
    head_dim: int,
    *,
    col_offset: int = 0,
    out: torch.Tensor | None = None,
    dst_offset: int = 0,
    cis_offset: int = 0,
    inplace: bool = False,
) -> torch.Tensor | None:
    """Exact fused ``apply_rope(norm(x), freqs_cis).to(bfloat16)`` on MPS BF16 autocast.

    ``x`` is a contiguous 3-D ``[B, N_src, W]`` BF16 projection whose columns
    ``[col_offset, col_offset + heads * head_dim)`` hold the heads. Writes BF16
    ``[B, N_dst, heads, head_dim]`` (in place when ``inplace=True`` and ``col_offset == 0``).
    Returns ``None`` when the fused kernel does not apply, so callers fall back to eager.
    """
    if (
        not isinstance(norm, RMSNorm)
        or not torch.is_autocast_enabled("mps")
        or torch.get_autocast_dtype("mps") != torch.bfloat16
        or x.dim() != 3
        or head_dim % 2 != 0
        or col_offset % 2 != 0
        or not _elementwise(x)
        or norm.weight.dtype != torch.float32
        or norm.weight.shape != (head_dim,)
        or not norm.weight.is_contiguous()
        or freqs_cis.dtype != torch.complex64
        or freqs_cis.device != x.device
        or freqs_cis.dim() != 2
        or freqs_cis.shape[1] != head_dim // 2
        or not freqs_cis.is_contiguous()
    ):
        return None
    batch, n_src, width = x.shape
    if width % 2 != 0 or col_offset + heads * head_dim > width:
        return None
    if cis_offset + n_src > freqs_cis.shape[0]:
        return None
    if inplace:
        if out is not None or dst_offset != 0 or col_offset != 0 or width != heads * head_dim:
            return None
        dst = x.view(batch, n_src, heads, head_dim)
        n_dst = n_src
    elif out is None:
        dst = torch.empty((batch, n_src, heads, head_dim), device=x.device, dtype=torch.bfloat16)
        n_dst = n_src
    else:
        if (
            out.dtype != torch.bfloat16
            or out.device != x.device
            or not out.is_contiguous()
            or out.dim() != 4
            or out.shape[0] != batch
            or out.shape[2] != heads
            or out.shape[3] != head_dim
            or dst_offset + n_src > out.shape[1]
        ):
            return None
        dst = out
        n_dst = out.shape[1]

    if col_offset == 0 and width == heads * head_dim:
        mean_sq = _mean_sq(x.view(batch, n_src, heads, head_dim))
    elif (
        col_offset % 4 == 0
        and width % 4 == 0
        and (heads * head_dim) % 4 == 0
        and batch * n_src * width < 2**31
    ):
        sq = torch.empty((batch, n_src, heads, head_dim), device=x.device, dtype=torch.float32)
        n4 = sq.numel() // 4
        _library().square_bf16_strided_to_f32(
            x,
            sq,
            (heads * head_dim) // 4,
            width // 4,
            col_offset // 4,
            threads=[n4],
            group_size=[min(256, n4)],
        )
        mean_sq = sq.mean(dim=-1, keepdim=True)
    else:
        view = x.narrow(2, col_offset, heads * head_dim).view(batch, n_src, heads, head_dim)
        mean_sq = _mean_sq_strided(view)

    half_d = head_dim // 2
    _library().qk_norm_rope_bf16(
        x,
        mean_sq,
        norm.weight,
        torch.view_as_real(freqs_cis),
        dst,
        n_src,
        n_dst,
        heads,
        half_d,
        width // 2,
        col_offset // 2,
        dst_offset,
        cis_offset,
        float(norm.eps),
        threads=[half_d, heads, batch * n_src],
        group_size=[min(64, half_d), min(4, heads), 1],
    )
    return dst


def silu_mul_(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """In-place ``a = silu(a) * b``, exact on MPS BF16/FP16 inference."""
    if (
        not torch.is_grad_enabled()
        and a.device.type == "mps"
        and a.dtype in (torch.bfloat16, torch.float16)
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
        and a.storage_offset() % 2 == 0
        and b.storage_offset() % 2 == 0
        and 0 < a.numel() < 2**31
        and a.numel() % 2 == 0
    ):
        if a.dtype == torch.bfloat16:
            # Honor _elementwise toggle (e.g. eager parity tests) even when shape[-1] % 4 == 2
            # (such as Iris-3B's SwiGLU hidden width 6826).
            probe = a.view(-1, 4) if a.numel() % 4 == 0 and a.storage_offset() % 4 == 0 else None
            if probe is not None:
                if not _elementwise(probe):
                    return torch.nn.functional.silu(a) * b
            elif a.numel() >= 4 and a.storage_offset() % 4 == 0:
                if not _elementwise(a.view(-1)[:4]):
                    return torch.nn.functional.silu(a) * b
            else:
                return torch.nn.functional.silu(a) * b
        suffix = "bf16" if a.dtype == torch.bfloat16 else "fp16"
        if a.numel() % 4 == 0 and a.storage_offset() % 4 == 0 and b.storage_offset() % 4 == 0:
            n = a.numel() // 4
            getattr(_library(), f"silu_mul4_{suffix}")(a, b, threads=[n], group_size=[min(256, n)])
        else:
            n = a.numel() // 2
            getattr(_library(), f"silu_mul2_{suffix}")(a, b, threads=[n], group_size=[min(256, n)])
        return a
    return torch.nn.functional.silu(a) * b


def gated_attn_transpose_(
    gate_logits: torch.Tensor, attn_out: torch.Tensor, token_offset: int = 0
) -> torch.Tensor | None:
    """In-place ``gate_logits = attn_out[:, :, offset:offset+N].transpose(1, 2).flatten(2) * sigmoid(gate_logits)``.

    ``gate_logits``: contiguous ``[B, N_out, H * D]`` (BF16/FP16); ``attn_out``: contiguous
    ``[B, H, N_attn, D]`` (BF16/FP16). Returns ``None`` if unsupported so caller can fall back.
    """
    if (
        torch.is_grad_enabled()
        or gate_logits.device.type != "mps"
        or attn_out.device != gate_logits.device
        or gate_logits.dtype not in (torch.bfloat16, torch.float16)
        or attn_out.dtype not in (torch.bfloat16, torch.float16)
        or gate_logits.dim() != 3
        or attn_out.dim() != 4
        or not gate_logits.is_contiguous()
        or not attn_out.is_contiguous()
        or not _aligned(gate_logits)
        or not _aligned(attn_out)
        or (gate_logits.dtype == torch.bfloat16 and not _elementwise(gate_logits))
    ):
        return None
    batch, n_out, dim = gate_logits.shape
    a_batch, heads, n_attn, head_dim = attn_out.shape
    if (
        batch != a_batch
        or heads * head_dim != dim
        or head_dim % 4 != 0
        or token_offset < 0
        or token_offset + n_out > n_attn
        or gate_logits.numel() >= 2**31
        or attn_out.numel() >= 2**31
    ):
        return None
    d4 = head_dim // 4
    g_name = "bf16" if gate_logits.dtype == torch.bfloat16 else "fp16"
    a_name = "bf16" if attn_out.dtype == torch.bfloat16 else "fp16"
    getattr(_library(), f"gated_attn_transpose_{g_name}_{a_name}")(
        gate_logits,
        attn_out,
        n_out,
        n_attn,
        heads,
        d4,
        token_offset,
        threads=[d4, heads, batch * n_out],
        group_size=[min(32, d4), min(8, heads), 1],
    )
    return gate_logits


def gelu_bf16_(x: torch.Tensor) -> torch.Tensor:
    """In-place exact BF16 GELU on MPS inference."""
    if _elementwise(x):
        n4 = x.numel() // 4
        _library().gelu_bf16_inplace(x, threads=[n4], group_size=[min(256, n4)])
        return x
    return torch.nn.functional.gelu(x)


# eager rounding points; PyTorch keeps the reduction
_TAILS = r"""
#include <c10/metal/special_math.h>
#include <metal_stdlib>
using namespace metal;

kernel void square_bf16_to_f32(
    device const bfloat4* x [[buffer(0)]], device float4* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  const float4 v = float4(x[i]);
  out[i] = v * v;
}

kernel void square_bf16_strided_to_f32(
    device const bfloat4* x [[buffer(0)]], device float4* out [[buffer(1)]],
    constant uint& out_width4 [[buffer(2)]], constant uint& src_stride4 [[buffer(3)]],
    constant uint& src_offset4 [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint row = i / out_width4;
  const uint col = i - row * out_width4;
  const float4 v = float4(x[row * src_stride4 + src_offset4 + col]);
  out[i] = v * v;
}

template <typename T>
inline float4 normed(
    device const vec<T, 4>* x, device const float* mean_sq, device const float4* w,
    float eps, uint i, uint2 p) {
  const float r = 1.0f / sqrt(mean_sq[p.y] + eps);
  return w[p.x] * float4(vec<T, 4>(float4(x[i]) * r));
}

// mod_a: scale, mod_b: shift
template <typename T, typename Out>
kernel void norm_modulate(
    device const vec<T, 4>* x [[buffer(0)]], device const float* mean_sq [[buffer(1)]],
    device const float4* w [[buffer(2)]], device const float* mod_a [[buffer(3)]],
    device const float* mod_b [[buffer(4)]], device vec<Out, 4>* out [[buffer(5)]],
    constant uint& width4 [[buffer(6)]], constant uint& rows_per_batch [[buffer(7)]],
    constant uint& mod_stride [[buffer(8)]], constant float& eps [[buffer(9)]],
    uint2 p [[thread_position_in_grid]]) {
  const uint i = p.y * width4 + p.x, m = p.y / rows_per_batch * mod_stride / 4 + p.x;
  const float4 one_plus = 1.0f + reinterpret_cast<device const float4*>(mod_a)[m];
  const float4 scaled = normed(x, mean_sq, w, eps, i, p) * one_plus;
  out[i] = vec<Out, 4>(scaled + reinterpret_cast<device const float4*>(mod_b)[m]);
}

// mod_a: gate, mod_b: the FP32 residual
kernel void gated_norm_residual(
    device const bfloat4* x [[buffer(0)]], device const float* mean_sq [[buffer(1)]],
    device const float4* w [[buffer(2)]], device const float* mod_a [[buffer(3)]],
    device const float* mod_b [[buffer(4)]], device float4* out [[buffer(5)]],
    constant uint& width4 [[buffer(6)]], constant uint& rows_per_batch [[buffer(7)]],
    constant uint& mod_stride [[buffer(8)]], constant float& eps [[buffer(9)]],
    uint2 p [[thread_position_in_grid]]) {
  const uint i = p.y * width4 + p.x, m = p.y / rows_per_batch * mod_stride / 4 + p.x;
  const float4 gated = reinterpret_cast<device const float4*>(mod_a)[m] * normed(x, mean_sq, w, eps, i, p);
  out[i] = reinterpret_cast<device const float4*>(mod_b)[i] + gated;
}

// BF16 residual + modulate(branch, shift, scale)
kernel void modulated_residual(
    device bfloat4* out [[buffer(0)]], device const bfloat4* x [[buffer(1)]],
    device const bfloat4* branch [[buffer(2)]], device const bfloat* scale [[buffer(3)]],
    device const bfloat* shift [[buffer(4)]], constant uint& width4 [[buffer(5)]],
    constant uint& mod_stride4 [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  const uint row = i / width4, m = row * mod_stride4 + (i - row * width4);
  const float4 one_plus = float4(bfloat4(1.0f + float4(reinterpret_cast<device const bfloat4*>(scale)[m])));
  const float4 scaled = float4(bfloat4(float4(branch[i]) * one_plus));
  const float4 shifted = float4(bfloat4(scaled + float4(reinterpret_cast<device const bfloat4*>(shift)[m])));
  out[i] = bfloat4(float4(x[i]) + shifted);
}

// autocast's BF16 cast of RMSNorm(x)
kernel void norm_operand(
    device bfloat4* out [[buffer(0)]], device const bfloat4* x [[buffer(1)]],
    device const float* mean_sq [[buffer(2)]], device const float4* w [[buffer(3)]],
    constant uint& width4 [[buffer(4)]], constant float& eps [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  const uint row = i / width4;
  out[i] = bfloat4(normed(x, mean_sq, w, eps, i, uint2(i - row * width4, row)));
}

// Exact fused Q/K RMSNorm tail + RoPE + BF16 autocast -> [B, N_dst, H, D]
kernel void qk_norm_rope_bf16(
    device const bfloat2* x [[buffer(0)]],
    device const float* mean_sq [[buffer(1)]],
    device const float2* weight [[buffer(2)]],
    device const float2* cis [[buffer(3)]],
    device bfloat2* out [[buffer(4)]],
    constant uint& n_src [[buffer(5)]],
    constant uint& n_dst [[buffer(6)]],
    constant uint& heads [[buffer(7)]],
    constant uint& half_d [[buffer(8)]],
    constant uint& src_row_stride2 [[buffer(9)]],
    constant uint& src_col_offset2 [[buffer(10)]],
    constant uint& dst_offset [[buffer(11)]],
    constant uint& cis_offset [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint p = pos.x;
  const uint head = pos.y;
  const uint bt = pos.z;
  const uint batch = bt / n_src;
  const uint token = bt - batch * n_src;
  const uint in_idx = bt * src_row_stride2 + src_col_offset2 + head * half_d + p;
  const uint m_idx = bt * heads + head;
  const float r = 1.0f / sqrt(mean_sq[m_idx] + eps);
  const float2 n = float2(bfloat2(float2(x[in_idx]) * r)) * weight[p];
  const float2 cs = cis[(cis_offset + token) * half_d + p];
  const uint out_idx = ((batch * n_dst + dst_offset + token) * heads + head) * half_d + p;
  out[out_idx] = bfloat2(float2(n.x * cs.x - n.y * cs.y, n.x * cs.y + n.y * cs.x));
}

template <typename T, int N>
kernel void silu_mul_inplace(
    device vec<T, N>* a [[buffer(0)]], device const vec<T, N>* b [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  const vec<float, N> va = vec<float, N>(a[i]);
  const vec<T, N> s = vec<T, N>(va / (1.0f + exp(-va)));
  a[i] = vec<T, N>(vec<float, N>(s) * vec<float, N>(b[i]));
}

template <typename GateT, typename AttnT>
kernel void gated_attn_transpose_inplace(
    device vec<GateT, 4>* gate [[buffer(0)]],
    device const vec<AttnT, 4>* attn [[buffer(1)]],
    constant uint& n_out [[buffer(2)]],
    constant uint& n_attn [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& d4 [[buffer(5)]],
    constant uint& token_offset [[buffer(6)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint j = pos.x;
  const uint head = pos.y;
  const uint bt = pos.z;
  const uint batch = bt / n_out;
  const uint token = bt - batch * n_out;
  const uint g_idx = (bt * heads + head) * d4 + j;
  const uint a_idx = ((batch * heads + head) * n_attn + token_offset + token) * d4 + j;
  const float4 gv = float4(gate[g_idx]);
  const vec<GateT, 4> sig = vec<GateT, 4>(1.0f / (1.0f + exp(-gv)));
  const vec<GateT, 4> av = vec<GateT, 4>(float4(attn[a_idx]));
  gate[g_idx] = vec<GateT, 4>(float4(av) * float4(sig));
}

inline bfloat exact_gelu_bf16(bfloat x) {
  const float v = float(x);
  if (v >= 5.0f) return x;
  if (v <= -10.0f && isfinite(v)) return bfloat(-0.0f);
  return bfloat(0.5f * v * (1.0f + c10::metal::erf(v * M_SQRT1_2_F)));
}

kernel void gelu_bf16_inplace(device bfloat4* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  bfloat4 v = x[i];
  x[i] = bfloat4(exact_gelu_bf16(v.x), exact_gelu_bf16(v.y), exact_gelu_bf16(v.z), exact_gelu_bf16(v.w));
}

template [[host_name("norm_modulate_float")]] kernel void norm_modulate<float, float>(
    device const float4*, device const float*, device const float4*, device const float*,
    device const float*, device float4*, constant uint&, constant uint&, constant uint&, constant float&, uint2);
template [[host_name("norm_modulate_bfloat")]] kernel void norm_modulate<bfloat, float>(
    device const bfloat4*, device const float*, device const float4*, device const float*,
    device const float*, device float4*, constant uint&, constant uint&, constant uint&, constant float&, uint2);
template [[host_name("norm_modulate_float_bf16")]] kernel void norm_modulate<float, bfloat>(
    device const float4*, device const float*, device const float4*, device const float*,
    device const float*, device bfloat4*, constant uint&, constant uint&, constant uint&, constant float&, uint2);
template [[host_name("norm_modulate_bfloat_bf16")]] kernel void norm_modulate<bfloat, bfloat>(
    device const bfloat4*, device const float*, device const float4*, device const float*,
    device const float*, device bfloat4*, constant uint&, constant uint&, constant uint&, constant float&, uint2);

template [[host_name("silu_mul4_bf16")]] kernel void silu_mul_inplace<bfloat, 4>(
    device bfloat4*, device const bfloat4*, uint);
template [[host_name("silu_mul2_bf16")]] kernel void silu_mul_inplace<bfloat, 2>(
    device bfloat2*, device const bfloat2*, uint);
template [[host_name("silu_mul4_fp16")]] kernel void silu_mul_inplace<half, 4>(
    device half4*, device const half4*, uint);
template [[host_name("silu_mul2_fp16")]] kernel void silu_mul_inplace<half, 2>(
    device half2*, device const half2*, uint);

template [[host_name("gated_attn_transpose_bf16_bf16")]] kernel void gated_attn_transpose_inplace<bfloat, bfloat>(
    device bfloat4*, device const bfloat4*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint3);
template [[host_name("gated_attn_transpose_fp16_fp16")]] kernel void gated_attn_transpose_inplace<half, half>(
    device half4*, device const half4*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint3);
template [[host_name("gated_attn_transpose_fp16_bf16")]] kernel void gated_attn_transpose_inplace<half, bfloat>(
    device half4*, device const bfloat4*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint3);
template [[host_name("gated_attn_transpose_bf16_fp16")]] kernel void gated_attn_transpose_inplace<bfloat, half>(
    device bfloat4*, device const half4*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint3);
"""


@cache
def _library():
    return torch.mps.compile_shader(_TAILS)


def _rows(mod: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return mod.reshape(x.shape[0], x.shape[-1])


def _aligned(t: torch.Tensor) -> bool:
    """Rows the kernels can read as aligned four-element vectors."""
    return t.stride(-1) == 1 and t.storage_offset() % 4 == 0 and (t.dim() < 2 or t.stride(-2) % 4 == 0)


def _fusable(norm: nn.Module, x: torch.Tensor, *mods: torch.Tensor) -> bool:
    if torch.is_grad_enabled() or x.device.type != "mps" or not isinstance(norm, RMSNorm):
        return False
    batch, width = x.shape[0], x.shape[-1]
    return (
        x.dim() == 3
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and _aligned(x)
        and width % 4 == 0
        and x.numel() < 2**31
        and norm.weight.dtype == torch.float32
        and norm.weight.shape == (width,)
        and _aligned(norm.weight)
        and all(
            m.dtype == torch.float32 and m.shape == (batch, 1, width) and _aligned(_rows(m, x)) for m in mods
        )
        and (batch == 1 or len({_rows(m, x).stride(0) for m in mods}) == 1)
    )


def _elementwise(x: torch.Tensor, *others: torch.Tensor) -> bool:
    """Contiguous BF16 MPS inference tensors shaped like ``x``."""
    return (
        not torch.is_grad_enabled()
        and x.device.type == "mps"
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 4 == 0
        and 0 < x.numel() < 2**31
        and all(
            t.dtype == x.dtype and t.shape == x.shape and t.is_contiguous() and _aligned(t)
            for t in (x, *others)
        )
    )


def _row_views(x: torch.Tensor, *mods: torch.Tensor) -> bool:
    """Rows of 3-D ``x`` at one aligned stride."""
    return x.dim() == 3 and all(
        m.dtype == x.dtype
        and m.shape == x.shape
        and _aligned(m)
        and m.stride(0) == x.shape[1] * m.stride(1)
        and x.shape[0] * m.stride(0) < 2**31
        for m in mods
    )


def _elementwise_out(name: str, x: torch.Tensor, *args) -> torch.Tensor:
    out = torch.empty_like(x)
    n4 = x.numel() // 4
    getattr(_library(), name)(out, x, *args, threads=[n4], group_size=[min(256, n4)])
    return out


def _mean_sq(x: torch.Tensor) -> torch.Tensor:
    if (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.storage_offset() % 4 == 0
        and 0 < x.numel() < 2**31
        and x.numel() % 4 == 0
    ):
        sq = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n4 = x.numel() // 4
        _library().square_bf16_to_f32(x, sq, threads=[n4], group_size=[min(256, n4)])
        return sq.mean(dim=-1, keepdim=True)
    return x.float().pow(2).mean(dim=-1, keepdim=True)


def _mean_sq_strided(x: torch.Tensor) -> torch.Tensor:
    return x.float().pow(2).mean(dim=-1, keepdim=True)


def _fused_out(
    name: str,
    norm: RMSNorm,
    x: torch.Tensor,
    mod_a: torch.Tensor,
    mod_b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, tokens, width = x.shape
    dst = torch.empty(x.shape, device=x.device, dtype=out_dtype) if out is None else out
    rows = batch * tokens
    getattr(_library(), name)(
        x, _mean_sq(x), norm.weight, mod_a, mod_b, dst, width // 4, tokens,
        mod_a.stride(0) if batch > 1 else 0, float(norm.eps),
        threads=[width // 4, rows], group_size=[min(64, width // 4), min(4, rows)],
    )  # fmt: skip
    return dst


def _fused(
    name: str, norm: RMSNorm, x: torch.Tensor, mod_a: torch.Tensor, mod_b: torch.Tensor
) -> torch.Tensor:
    return _fused_out(name, norm, x, mod_a, mod_b)


class SharedCoreModulation(nn.Module):
    """One shared modulation core plus a per-block low-rank residual.

    ``m_i(c) = m_shared(c) + U_i V_i c`` with ``V_i: D -> r`` and
    ``U_i: r -> 6D``, both bias-free. The core is one ``Linear(D, 6D)`` per
    stream, owned by the model and shared by every patch block; it is
    deliberately NOT registered as a submodule here, so it appears exactly once
    in ``parameters()`` and once in ``state_dict()`` instead of once per block.

    Drop-in for the ``nn.Linear(dim, 6 * dim)`` it replaces: identical
    ``[..., 6*D]`` output layout (shift/scale/gate for attention, then for the
    MLP).

    Zero-init (``model.adaln_zero_init``): the core and ``adaln_up`` (U) are
    zeroed by the model's leaf-name scan, which leaves the block exactly as
    identity-at-init as the per-block projection. ``down`` (V) deliberately
    keeps its default init -- with both factors zero the residual's gradient is
    identically zero and the branch could never train.
    """

    def __init__(self, dim: int, rank: int, core: nn.Linear):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"model.modulation_rank must be positive, got {rank}")
        self.down = nn.Linear(dim, rank, bias=False)
        self.adaln_up = nn.Linear(rank, 6 * dim, bias=False)
        self._core = (core,)  # tuple hides the shared core from nn.Module registration

    @property
    def core(self) -> nn.Linear:
        return self._core[0]

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.core(cond) + self.adaln_up(self.down(cond))


class SharedCoreBias(nn.Module):
    """One shared modulation core plus a per-block learned bias (adaLN-single).

    ``m_i(c) = m_shared(c) + b_i``. The block-specific term is unconditional, so
    every block reads the same timestep response and only shifts it by a learned
    constant, the most aggressive sharing that still lets blocks differ at all.

    Same contract as :class:`SharedCoreModulation`: the core is owned by the
    model and hidden from registration here, and the ``[..., 6*D]`` output layout
    is unchanged.

    The bias starts at zero, which makes the block identity-at-init whenever the
    core is (``model.adaln_zero_init``) without needing the zero-init scan to
    know about it. Unlike the low-rank residual there is no dead-branch hazard:
    a bias always receives gradient regardless of the core's value.
    """

    def __init__(self, dim: int, core: nn.Linear):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(6 * dim))
        self._core = (core,)  # tuple hides the shared core from nn.Module registration

    @property
    def core(self) -> nn.Linear:
        return self._core[0]

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.core(cond) + self.bias


class ModulationBuilder:
    """Builds a block's per-stream adaLN projection for the configured mode.

    ``per_block`` returns a plain ``nn.Linear(dim, 6 * dim, bias=True)`` per
    block. ``shared_lowrank`` returns a
    :class:`SharedCoreModulation` bound to a per-stream core created on first
    request inside ``cores``, a ``ModuleDict`` owned by the model.
    ``shared_bias`` returns a :class:`SharedCoreBias` bound to that same core.

    Streams are named by the caller: the dual-stream block asks for ``img`` and
    ``txt``, the single-stream block for one ``shared`` projection.
    ``stream_aliases`` redirects one stream name onto another's core, which is
    how a hybrid trunk keeps its single-stream half on the dual half's ``img``
    core instead of allocating a third one.
    """

    MODES = ("per_block", "shared_lowrank", "shared_bias")
    SHARED = ("shared_lowrank", "shared_bias")

    def __init__(
        self,
        dim: int,
        mode: str = "per_block",
        rank: int = 64,
        cores: nn.ModuleDict | None = None,
        stream_aliases: dict[str, str] | None = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"model.modulation must be one of {self.MODES}, got {mode!r}")
        if mode in self.SHARED and cores is None:
            raise ValueError(f"{mode} modulation needs a core container owned by the model")
        self.dim = dim
        self.mode = mode
        self.rank = rank
        self.cores = cores
        self.stream_aliases = stream_aliases or {}

    def __call__(self, stream: str) -> nn.Module:
        if self.mode == "per_block":
            return nn.Linear(self.dim, 6 * self.dim, bias=True)
        key = f"adaln_{self.stream_aliases.get(stream, stream)}"
        if key not in self.cores:
            self.cores[key] = nn.Linear(self.dim, 6 * self.dim, bias=True)
        core = self.cores[key]
        if self.mode == "shared_bias":
            return SharedCoreBias(self.dim, core)
        return SharedCoreModulation(self.dim, self.rank, core)
