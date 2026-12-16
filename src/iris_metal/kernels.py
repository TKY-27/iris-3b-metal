"""Fused Metal kernels for the transformer trunk, pixel stage and Qwen3-VL encoder, with PyTorch references.

- ``qk_norm_rope_nhd``: per-head RMSNorm + RoPE -> token-major ``[B, N, H, 128]``
  (in place when eligible) with vectorized 4-element loads/stores and divisor-aligned
  threadgroups.
- ``qk_norm_rope_pair``: fused single-dispatch Q+K RMSNorm + RoPE from a packed
  projection such as PiT ``qkv``.
- ``rms_norm_modulate``: single-pass register-cached RMSNorm + adaLN modulation
  + downcast, specialized zero-spill for ``D=2560`` and supporting strided batch slices
  and optional caller-provided ``out``.
- ``gated_residual_rms_norm_``: single-pass register-cached sandwich post-norm +
  adaLN gate + residual add, in place on the FP32 residual stream (specialized zero-spill
  for ``D=2560``).
- ``gated_residual_norm_modulate_``: bitwise-exact fusion of
  ``gated_residual_rms_norm_`` and the next branch's ``rms_norm_modulate``,
  reusing the updated FP32 residual in registers without a DRAM round-trip
  (specialized zero-spill for ``D=2560``, byte-range non-overlap checks for shared
  workspace slabs).
- ``flash_attn_gqa_gated`` / ``flash_attn_gqa_gated_``: Metal 4.0 / Apple10 NAX
  ``mpp::tensor_ops::matmul2d`` FlashAttention operating directly on token-major
  ``[B, N, H, 128]`` tensors with zero transpose copies, zero-barrier direct-device
  ``BK=32`` K/V streaming, lazy scaled-max online softmax, fused in-place single-stream
  or dual-stream ``sigmoid(gate)`` epilogue, and ungated PiT MHA direct output, with
  clean fallback on non-NAX Macs / CPU.
- ``swiglu_up_nax``: Metal 4.0 / Apple10 NAX Dual-GEMM fused SwiGLU
  ``silu(x @ w1^T) * (x @ w3^T)`` eliminating both intermediate up-projection buffers
  (``64x64x32`` 4-SIMD for large batches and ``32x64x32`` 2-SIMD fast path for small
  ``M <= 48`` such as Qwen3-VL and short text streams), with clean fallback on non-NAX
  Macs / CPU.
- ``silu_mul_``: exact ILP=2 in-place SwiGLU ``a = silu(a) * b`` for BF16/FP16.
- ``gated_attn_transpose_``: exact in-place ``[B, H, N, D] -> [B, N, H*D]``
  attention output transpose + sigmoid content gate multiply.
- ``pixel_embed_norm``: fused ``PixelEmbedder`` (projection + separable 1D
  sincos pos + patchify) and first ``pixel_rms_norm`` in one pass, with optional
  pre-allocated ``pixels_out`` and ``normed_out``.
- ``pixel_mlp_``: the per-pixel half of a pixel-transformer block using branchless
  bit-exact BF16 GELU, with byte-range non-overlap checks for shared workspace slabs.
- ``pixel_mlp_final``: final pixel-transformer block fusing ``pixel_mlp_``
  (skipping the dead ``pixels`` write), ``final_layer.norm``,
  ``final_layer.linear``, unpatchify and FP32 image scatter-write in one pass,
  supporting optional ``out`` and ``patch_offset`` for tiled PiT execution.
- ``qwen_rms_norm``, ``qwen_residual_rms_norm_``, ``qwen_qk_norm_rope_``: fused
  Qwen3-VL kernels matching ``text.py``'s exact BF16 rounding boundaries
  (``weight * (x32 * rsqrt(mean(x32^2) + eps)).to(bf16)`` and separate BF16 rotary
  products for Neox split-half RoPE).

Rounding in the DiT trunk kernels is deliberately coarser-grained than the upstream
autocast path, which rounds after nearly every elementwise op: norms, gains, modulation
and rotation are computed in FP32 and rounded once on store. That is closer to an FP32
forward, not bit-identical to the reference. Queries and keys are bounded by their
RMSNorm, so they may be stored in FP16, which holds them with 8x the precision of BF16.

The ``float*`` kernel arguments (DiT norm gains, rotary tables, modulation) must
be FP32; the wrappers check this, since a BF16 gain would be misread silently.
"""

import math
from functools import cache

import torch
import torch.nn.functional as F

HEAD_DIM = 128

_SOURCE = r"""
#include <c10/metal/special_math.h>
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define IRIS_HAS_NAX 1
#else
#define IRIS_HAS_NAX 0
#endif
using namespace metal;

// One-thread hardware invariant probe run once when _library() initializes.
// All 4-SIMD (128-thread) row kernels index sh_ss[4] assuming SIMD width == 32.
kernel void iris_simd_width(
    device uint* out [[buffer(0)]],
    uint simd_width [[threads_per_simdgroup]]) {
  out[0] = simd_width;
}

// Interleaved float2 (cos, sin) table, writing token-major [B, N_dst, H, 128]
// (which can alias src for zero-allocation in-place single-stream Q/K).
// Vectorized 4-element loads/stores (32 lanes * 4 = 128) with zero-division
// batch indexing for B == 1 and B == 2.
template <typename T, typename U>
kernel void qk_norm_rope_nhd_v4(
    device const T* src [[buffer(0)]],
    device U* dst [[buffer(1)]],
    device const float4* w4 [[buffer(2)]],
    device const float4* cis4 [[buffer(3)]],
    constant uint& batch_size [[buffer(4)]],
    constant uint& n_src [[buffer(5)]],
    constant uint& n_dst [[buffer(6)]],
    constant uint& heads [[buffer(7)]],
    constant uint& dst_offset [[buffer(8)]],
    constant uint& cis_offset [[buffer(9)]],
    constant uint& row_stride [[buffer(10)]],
    constant uint& col_offset [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint head = pos.y;
  if (head >= heads) {
    return;
  }
  const uint bt = pos.z;
  uint batch, token;
  if (batch_size == 1u) {
    batch = 0u;
    token = bt;
  } else if (batch_size == 2u) {
    batch = (bt >= n_src) ? 1u : 0u;
    token = bt - batch * n_src;
  } else {
    batch = bt / n_src;
    token = bt - batch * n_src;
  }

  device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(
      src + (bt * row_stride + col_offset + head * 128));
  const float4 x = float4(x4[lane]);
  const float ss = simd_sum(dot(x, x));
  const float r = rsqrt(ss * (1.0f / 128.0f) + eps);
  const float4 n = x * (r * w4[lane]);

  const float4 cs = cis4[(cis_offset + token) * 32 + lane];
  const float4 y = float4(
      n.x * cs.x - n.y * cs.y,
      n.x * cs.y + n.y * cs.x,
      n.z * cs.z - n.w * cs.w,
      n.z * cs.w + n.w * cs.z);

  const uint out_token = dst_offset + token;
  device vec<U, 4>* y4 = reinterpret_cast<device vec<U, 4>*>(
      dst + (((batch * n_dst + out_token) * heads + head) * 128));
  y4[lane] = vec<U, 4>(y);
}

// 2-aligned fallback for callers passing non-4-aligned storage_offset/col_offset/width.
template <typename T, typename U>
kernel void qk_norm_rope_nhd_v2(
    device const T* src [[buffer(0)]],
    device U* dst [[buffer(1)]],
    device const float2* w2 [[buffer(2)]],
    device const float2* cis [[buffer(3)]],
    constant uint& batch_size [[buffer(4)]],
    constant uint& n_src [[buffer(5)]],
    constant uint& n_dst [[buffer(6)]],
    constant uint& heads [[buffer(7)]],
    constant uint& dst_offset [[buffer(8)]],
    constant uint& cis_offset [[buffer(9)]],
    constant uint& row_stride [[buffer(10)]],
    constant uint& col_offset [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint head = pos.y;
  if (head >= heads) {
    return;
  }
  const uint bt = pos.z;
  uint batch, token;
  if (batch_size == 1u) {
    batch = 0u;
    token = bt;
  } else if (batch_size == 2u) {
    batch = (bt >= n_src) ? 1u : 0u;
    token = bt - batch * n_src;
  } else {
    batch = bt / n_src;
    token = bt - batch * n_src;
  }

  device const vec<T, 2>* x2 = reinterpret_cast<device const vec<T, 2>*>(
      src + (bt * row_stride + col_offset + head * 128));
  const float2 a = float2(x2[lane]);
  const float2 b = float2(x2[32 + lane]);

  const float ss = simd_sum(dot(a, a) + dot(b, b));
  const float r = rsqrt(ss * (1.0f / 128.0f) + eps);
  const float2 na = a * (r * w2[lane]);
  const float2 nb = b * (r * w2[32 + lane]);

  const uint ct = (cis_offset + token) * 64;
  const float2 csa = cis[ct + lane];
  const float2 csb = cis[ct + 32 + lane];

  const uint out_token = dst_offset + token;
  device vec<U, 2>* y2 = reinterpret_cast<device vec<U, 2>*>(
      dst + (((batch * n_dst + out_token) * heads + head) * 128));
  y2[lane] = vec<U, 2>(float2(na.x * csa.x - na.y * csa.y, na.x * csa.y + na.y * csa.x));
  y2[32 + lane] = vec<U, 2>(float2(nb.x * csb.x - nb.y * csb.y, nb.x * csb.y + nb.y * csb.x));
}

// Fused Q+K per-head RMSNorm + RoPE from a single packed projection (e.g. PiT qkv).
template <typename T, typename U>
kernel void qk_norm_rope_pair_v4(
    device const T* src [[buffer(0)]],
    device U* q_dst [[buffer(1)]],
    device U* k_dst [[buffer(2)]],
    device const float4* qw4 [[buffer(3)]],
    device const float4* kw4 [[buffer(4)]],
    device const float4* cis4 [[buffer(5)]],
    constant uint& batch_size [[buffer(6)]],
    constant uint& n_src [[buffer(7)]],
    constant uint& n_dst [[buffer(8)]],
    constant uint& q_heads [[buffer(9)]],
    constant uint& k_heads [[buffer(10)]],
    constant uint& dst_offset [[buffer(11)]],
    constant uint& cis_offset [[buffer(12)]],
    constant uint& row_stride [[buffer(13)]],
    constant uint& q_col_offset [[buffer(14)]],
    constant uint& k_col_offset [[buffer(15)]],
    constant float& q_eps [[buffer(16)]],
    constant float& k_eps [[buffer(17)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint h = pos.y;
  if (h >= q_heads + k_heads) {
    return;
  }
  const uint bt = pos.z;
  uint batch, token;
  if (batch_size == 1u) {
    batch = 0u;
    token = bt;
  } else if (batch_size == 2u) {
    batch = (bt >= n_src) ? 1u : 0u;
    token = bt - batch * n_src;
  } else {
    batch = bt / n_src;
    token = bt - batch * n_src;
  }

  const bool is_q = (h < q_heads);
  const uint head = is_q ? h : (h - q_heads);
  const uint col_off = is_q ? q_col_offset : k_col_offset;
  device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(
      src + (bt * row_stride + col_off + head * 128));
  const float4 x = float4(x4[lane]);
  const float ss = simd_sum(dot(x, x));
  const float r = rsqrt(ss * (1.0f / 128.0f) + (is_q ? q_eps : k_eps));
  const float4 n = x * (r * (is_q ? qw4[lane] : kw4[lane]));

  const float4 cs = cis4[(cis_offset + token) * 32 + lane];
  const float4 y = float4(
      n.x * cs.x - n.y * cs.y,
      n.x * cs.y + n.y * cs.x,
      n.z * cs.z - n.w * cs.w,
      n.z * cs.w + n.w * cs.z);

  const uint out_token = dst_offset + token;
  const uint dst_heads = is_q ? q_heads : k_heads;
  device U* dst = is_q ? q_dst : k_dst;
  device vec<U, 4>* y4 = reinterpret_cast<device vec<U, 4>*>(
      dst + (((batch * n_dst + out_token) * dst_heads + head) * 128));
  y4[lane] = vec<U, 4>(y);
}

#define INSTANTIATE_QK(T, U)                                                                     \
  template [[host_name("qk_norm_rope_nhd_" #T "_" #U)]] kernel void qk_norm_rope_nhd_v4<T, U>(   \
      device const T*, device U*, device const float4*, device const float4*,                    \
      constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,            \
      constant uint&, constant uint&, constant uint&, constant float&, uint3);                   \
  template [[host_name("qk_norm_rope_nhd2_" #T "_" #U)]] kernel void qk_norm_rope_nhd_v2<T, U>(  \
      device const T*, device U*, device const float2*, device const float2*,                    \
      constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,            \
      constant uint&, constant uint&, constant uint&, constant float&, uint3);                   \
  template [[host_name("qk_norm_rope_pair_" #T "_" #U)]] kernel void qk_norm_rope_pair_v4<T, U>( \
      device const T*, device U*, device U*, device const float4*, device const float4*,         \
      device const float4*, constant uint&, constant uint&, constant uint&, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,            \
      constant uint&, constant float&, constant float&, uint3);

// every (projection, attention) dtype pair: trunk and pixel stage times --attention
INSTANTIATE_QK(float, float);
INSTANTIATE_QK(float, bfloat);
INSTANTIATE_QK(float, half);
INSTANTIATE_QK(bfloat, bfloat);
INSTANTIATE_QK(bfloat, half);
INSTANTIATE_QK(bfloat, float);
INSTANTIATE_QK(half, half);
INSTANTIATE_QK(half, bfloat);
INSTANTIATE_QK(half, float);

// Single-pass 4-SIMD (128-thread) row kernels.
// FIXED_VECS == 5 specializes WIDTH == 2560 (128 * 5 * 4) with full loop unrolling
// so float4 cached[5] scalarizes into 20 pure registers (zero stack spill).
// FIXED_VECS == 0 keeps the generic kernel for arbitrary width % 128 == 0.
constant constexpr uint ROW_TG = 128;
constant constexpr uint MAX_REG_VECS = 8;

template <typename T, typename U, uint FIXED_VECS>
kernel void rms_norm_modulate(
    device const T* x [[buffer(0)]],
    device U* out [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& width [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& mod_stride [[buffer(8)]],
    constant uint& x_batch_stride [[buffer(9)]],
    constant uint& out_batch_stride [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint token = tg_pos.x;
  const uint batch = tg_pos.y;
  threadgroup float sh_ss[4];

  if constexpr (FIXED_VECS > 0) {
    constexpr uint WIDTH = ROW_TG * FIXED_VECS * 4;
    device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(
        x + batch * x_batch_stride + token * WIDTH);
    device vec<U, 4>* o4 = reinterpret_cast<device vec<U, 4>*>(
        out + batch * out_batch_stride + token * WIDTH);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* sh4 = reinterpret_cast<device const float4*>(shift + batch * mod_stride);
    device const float4* sc4 = reinterpret_cast<device const float4*>(scale + batch * mod_stride);

    float4 cached[FIXED_VECS];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 v = float4(x4[j]);
      cached[k] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(WIDTH) + eps);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 h = cached[k] * r * w4[j];
      o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
    }
  } else {
    const uint width4 = width >> 2;
    device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(
        x + batch * x_batch_stride + token * width);
    device vec<U, 4>* o4 = reinterpret_cast<device vec<U, 4>*>(
        out + batch * out_batch_stride + token * width);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* sh4 = reinterpret_cast<device const float4*>(shift + batch * mod_stride);
    device const float4* sc4 = reinterpret_cast<device const float4*>(scale + batch * mod_stride);

    if (width4 <= ROW_TG * MAX_REG_VECS) {
      float4 cached[MAX_REG_VECS];
      float ss = 0.0f;
      uint k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 v = float4(x4[j]);
        cached[k] = v;
        ss += dot(v, v);
      }
      ss = simd_sum(ss);
      if (lane == 0) sh_ss[sid] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
      const float r = rsqrt(tot / float(width) + eps);
      k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 h = cached[k] * r * w4[j];
        o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
      }
    } else {
      float ss = 0.0f;
      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 v = float4(x4[j]);
        ss += dot(v, v);
      }
      ss = simd_sum(ss);
      if (lane == 0) sh_ss[sid] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
      const float r = rsqrt(tot / float(width) + eps);
      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 h = float4(x4[j]) * r * w4[j];
        o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
      }
    }
  }
}

template <typename T, uint FIXED_VECS>
kernel void gated_residual_rms_norm(
    device float* residual [[buffer(0)]],
    device const T* branch [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& mod_stride [[buffer(7)]],
    constant uint& res_batch_stride [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint token = tg_pos.x;
  const uint batch = tg_pos.y;
  const uint row = batch * tokens + token;
  threadgroup float sh_ss[4];

  if constexpr (FIXED_VECS > 0) {
    constexpr uint WIDTH = ROW_TG * FIXED_VECS * 4;
    device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * WIDTH);
    device float4* x4 = reinterpret_cast<device float4*>(
        residual + batch * res_batch_stride + token * WIDTH);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* g4 = reinterpret_cast<device const float4*>(gate + batch * mod_stride);

    float4 cached[FIXED_VECS];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 v = float4(b4[j]);
      cached[k] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(WIDTH) + eps);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      x4[j] += g4[j] * (cached[k] * r * w4[j]);
    }
  } else {
    const uint width4 = width >> 2;
    device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * width);
    device float4* x4 = reinterpret_cast<device float4*>(
        residual + batch * res_batch_stride + token * width);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* g4 = reinterpret_cast<device const float4*>(gate + batch * mod_stride);

    if (width4 <= ROW_TG * MAX_REG_VECS) {
      float4 cached[MAX_REG_VECS];
      float ss = 0.0f;
      uint k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 v = float4(b4[j]);
        cached[k] = v;
        ss += dot(v, v);
      }
      ss = simd_sum(ss);
      if (lane == 0) sh_ss[sid] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
      const float r = rsqrt(tot / float(width) + eps);
      k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        x4[j] += g4[j] * (cached[k] * r * w4[j]);
      }
    } else {
      float ss = 0.0f;
      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 v = float4(b4[j]);
        ss += dot(v, v);
      }
      ss = simd_sum(ss);
      if (lane == 0) sh_ss[sid] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
      const float r = rsqrt(tot / float(width) + eps);
      for (uint j = tid; j < width4; j += ROW_TG) {
        x4[j] += g4[j] * (float4(b4[j]) * r * w4[j]);
      }
    }
  }
}

template <typename T, typename U, uint FIXED_VECS>
kernel void gated_residual_norm_modulate(
    device float* residual [[buffer(0)]],
    device const T* branch [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* next_weight [[buffer(4)]],
    device const float* next_shift [[buffer(5)]],
    device const float* next_scale [[buffer(6)]],
    device U* out [[buffer(7)]],
    constant uint& tokens [[buffer(8)]],
    constant uint& width [[buffer(9)]],
    constant uint& res_batch_stride [[buffer(10)]],
    constant uint& out_batch_stride [[buffer(11)]],
    constant uint& post_mod_stride [[buffer(12)]],
    constant uint& next_mod_stride [[buffer(13)]],
    constant float& post_eps [[buffer(14)]],
    constant float& next_eps [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint token = tg_pos.x;
  const uint batch = tg_pos.y;
  const uint row = batch * tokens + token;
  threadgroup float sh_ss1[4], sh_ss2[4];

  if constexpr (FIXED_VECS > 0) {
    constexpr uint WIDTH = ROW_TG * FIXED_VECS * 4;
    device float4* x4 = reinterpret_cast<device float4*>(
        residual + batch * res_batch_stride + token * WIDTH);
    device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * WIDTH);
    device vec<U, 4>* o4 = reinterpret_cast<device vec<U, 4>*>(
        out + batch * out_batch_stride + token * WIDTH);
    device const float4* pw4 = reinterpret_cast<device const float4*>(post_weight);
    device const float4* g4 = reinterpret_cast<device const float4*>(gate + batch * post_mod_stride);
    device const float4* nw4 = reinterpret_cast<device const float4*>(next_weight);
    device const float4* sh4 = reinterpret_cast<device const float4*>(next_shift + batch * next_mod_stride);
    device const float4* sc4 = reinterpret_cast<device const float4*>(next_scale + batch * next_mod_stride);

    float4 cached[FIXED_VECS];
    float ss1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 v = float4(b4[j]);
      cached[k] = v;
      ss1 += dot(v, v);
    }
    ss1 = simd_sum(ss1);
    if (lane == 0) sh_ss1[sid] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = (sh_ss1[0] + sh_ss1[1]) + (sh_ss1[2] + sh_ss1[3]);
    const float r1 = rsqrt(tot1 / float(WIDTH) + post_eps);

    float ss2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 nx = x4[j] + g4[j] * (cached[k] * r1 * pw4[j]);
      x4[j] = nx;
      cached[k] = nx;
      ss2 += dot(nx, nx);
    }
    ss2 = simd_sum(ss2);
    if (lane == 0) sh_ss2[sid] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot2 = (sh_ss2[0] + sh_ss2[1]) + (sh_ss2[2] + sh_ss2[3]);
    const float r2 = rsqrt(tot2 / float(WIDTH) + next_eps);

    #pragma clang loop unroll(full)
    for (uint k = 0; k < FIXED_VECS; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 h = cached[k] * r2 * nw4[j];
      o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
    }
  } else {
    const uint width4 = width >> 2;
    device float4* x4 = reinterpret_cast<device float4*>(
        residual + batch * res_batch_stride + token * width);
    device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * width);
    device vec<U, 4>* o4 = reinterpret_cast<device vec<U, 4>*>(
        out + batch * out_batch_stride + token * width);
    device const float4* pw4 = reinterpret_cast<device const float4*>(post_weight);
    device const float4* g4 = reinterpret_cast<device const float4*>(gate + batch * post_mod_stride);
    device const float4* nw4 = reinterpret_cast<device const float4*>(next_weight);
    device const float4* sh4 = reinterpret_cast<device const float4*>(next_shift + batch * next_mod_stride);
    device const float4* sc4 = reinterpret_cast<device const float4*>(next_scale + batch * next_mod_stride);

    if (width4 <= ROW_TG * MAX_REG_VECS) {
      float4 cached[MAX_REG_VECS];
      float ss1 = 0.0f;
      uint k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 v = float4(b4[j]);
        cached[k] = v;
        ss1 += dot(v, v);
      }
      ss1 = simd_sum(ss1);
      if (lane == 0) sh_ss1[sid] = ss1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot1 = (sh_ss1[0] + sh_ss1[1]) + (sh_ss1[2] + sh_ss1[3]);
      const float r1 = rsqrt(tot1 / float(width) + post_eps);

      float ss2 = 0.0f;
      k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 nx = x4[j] + g4[j] * (cached[k] * r1 * pw4[j]);
        x4[j] = nx;
        cached[k] = nx;
        ss2 += dot(nx, nx);
      }
      ss2 = simd_sum(ss2);
      if (lane == 0) sh_ss2[sid] = ss2;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot2 = (sh_ss2[0] + sh_ss2[1]) + (sh_ss2[2] + sh_ss2[3]);
      const float r2 = rsqrt(tot2 / float(width) + next_eps);

      k = 0;
      for (uint j = tid; j < width4; j += ROW_TG, ++k) {
        const float4 h = cached[k] * r2 * nw4[j];
        o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
      }
    } else {
      float ss1 = 0.0f;
      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 v = float4(b4[j]);
        ss1 += dot(v, v);
      }
      ss1 = simd_sum(ss1);
      if (lane == 0) sh_ss1[sid] = ss1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot1 = (sh_ss1[0] + sh_ss1[1]) + (sh_ss1[2] + sh_ss1[3]);
      const float r1 = rsqrt(tot1 / float(width) + post_eps);

      float ss2 = 0.0f;
      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 nx = x4[j] + g4[j] * (float4(b4[j]) * r1 * pw4[j]);
        x4[j] = nx;
        ss2 += dot(nx, nx);
      }
      ss2 = simd_sum(ss2);
      if (lane == 0) sh_ss2[sid] = ss2;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float tot2 = (sh_ss2[0] + sh_ss2[1]) + (sh_ss2[2] + sh_ss2[3]);
      const float r2 = rsqrt(tot2 / float(width) + next_eps);

      for (uint j = tid; j < width4; j += ROW_TG) {
        const float4 h = x4[j] * r2 * nw4[j];
        o4[j] = vec<U, 4>(h * (1.0f + sc4[j]) + sh4[j]);
      }
    }
  }
}

#define INSTANTIATE_ROW(T, U)                                                                           \
  template [[host_name("rms_norm_modulate_" #T "_" #U)]] kernel void rms_norm_modulate<T, U, 0>(        \
      device const T*, device U*, device const float*, device const float*, device const float*,        \
      constant uint&, constant uint&, constant float&, constant uint&, constant uint&, constant uint&,  \
      uint, uint, uint, uint3);                                                                         \
  template [[host_name("rms_norm_modulate_2560_" #T "_" #U)]] kernel void rms_norm_modulate<T, U, 5>(   \
      device const T*, device U*, device const float*, device const float*, device const float*,        \
      constant uint&, constant uint&, constant float&, constant uint&, constant uint&, constant uint&,  \
      uint, uint, uint, uint3);

INSTANTIATE_ROW(float, bfloat);
INSTANTIATE_ROW(float, float);
INSTANTIATE_ROW(float, half);

#define INSTANTIATE_RESIDUAL(T)                                                                         \
  template [[host_name("gated_residual_rms_norm_" #T)]] kernel void gated_residual_rms_norm<T, 0>(      \
      device float*, device const T*, device const float*, device const float*,                         \
      constant uint&, constant uint&, constant float&, constant uint&, constant uint&,                  \
      uint, uint, uint, uint3);                                                                         \
  template [[host_name("gated_residual_rms_norm_2560_" #T)]] kernel void gated_residual_rms_norm<T, 5>( \
      device float*, device const T*, device const float*, device const float*,                         \
      constant uint&, constant uint&, constant float&, constant uint&, constant uint&,                  \
      uint, uint, uint, uint3);

INSTANTIATE_RESIDUAL(bfloat);
INSTANTIATE_RESIDUAL(float);
INSTANTIATE_RESIDUAL(half);

#define INSTANTIATE_RESIDUAL_MOD(T, U)                                                                          \
  template [[host_name("gated_residual_norm_modulate_" #T "_" #U)]] kernel void                                 \
  gated_residual_norm_modulate<T, U, 0>(                                                                        \
      device float*, device const T*, device const float*, device const float*, device const float*,            \
      device const float*, device const float*, device U*, constant uint&, constant uint&, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant float&, constant float&,                         \
      uint, uint, uint, uint3);                                                                                 \
  template [[host_name("gated_residual_norm_modulate_2560_" #T "_" #U)]] kernel void                            \
  gated_residual_norm_modulate<T, U, 5>(                                                                        \
      device float*, device const T*, device const float*, device const float*, device const float*,            \
      device const float*, device const float*, device U*, constant uint&, constant uint&, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant float&, constant float&,                         \
      uint, uint, uint, uint3);

INSTANTIATE_RESIDUAL_MOD(float, float);
INSTANTIATE_RESIDUAL_MOD(float, bfloat);
INSTANTIATE_RESIDUAL_MOD(float, half);
INSTANTIATE_RESIDUAL_MOD(bfloat, bfloat);
INSTANTIATE_RESIDUAL_MOD(bfloat, half);
INSTANTIATE_RESIDUAL_MOD(bfloat, float);
INSTANTIATE_RESIDUAL_MOD(half, half);
INSTANTIATE_RESIDUAL_MOD(half, bfloat);
INSTANTIATE_RESIDUAL_MOD(half, float);

// Pixel stage, one thread per pixel with its 16 channels vectorized as 4 x bfloat4.
// Weights (4.3 KiB) are loaded once per 256-thread threadgroup into threadgroup memory.
constant constexpr int PIX = 16;
constant constexpr int PIX4 = 4;
constant constexpr int PIX_HIDDEN = 64;

inline float round_bf16(float x) {
  return float(bfloat(x));
}

inline float4 round_bf16_4(float4 x) {
  return float4(bfloat4(x));
}

// Branchless bit-exact BF16 GELU: verified 0 mismatches across all 65,536 BF16
// bit patterns (including -0.0, +0.0, NaN, +-Inf, and subnormals) on Apple M5.
inline float fast_exact_gelu_bf16(float a) {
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

inline void store_normed4(
    device bfloat4* out4, thread const float4* x4, threadgroup const float4* w4, float eps) {
  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
  #pragma clang loop unroll(full)
  for (int c = 0; c < PIX4; ++c) {
    out4[c] = bfloat4(x4[c] * r * w4[c]);
  }
}

// Fused PixelEmbedder (proj + optional separable 1D sincos pos + patchify) + block0.norm1.
// x: [B, C, H, W] FP32 (C = 3 or 4); writes pixels and normed_out in [B*Hp*Wp, p*p, 16] BF16.
// pos_w: [W, 8] BF16 (2 x bfloat4 per x); pos_h: [H, 8] BF16 (2 x bfloat4 per y).
kernel void pixel_embed_norm(
    device const float* x [[buffer(0)]],
    device const bfloat* proj_w [[buffer(1)]],
    device const bfloat* proj_b [[buffer(2)]],
    device const bfloat4* pos_w [[buffer(3)]],
    device const bfloat4* pos_h [[buffer(4)]],
    device const float4* norm_w [[buffer(5)]],
    device bfloat4* pixels_out [[buffer(6)]],
    device bfloat4* normed_out [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& channels [[buffer(9)]],
    constant uint& height [[buffer(10)]],
    constant uint& width [[buffer(11)]],
    constant uint& patch [[buffer(12)]],
    constant uint& has_pos [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint idx [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float w_proj[PIX * 4];
  threadgroup float b_proj[PIX];
  threadgroup float4 nw4[PIX4];
  if (tid < PIX * channels) {
    w_proj[tid] = float(proj_w[tid]);
  }
  if (tid < PIX) {
    b_proj[tid] = float(proj_b[tid]);
  }
  if (tid < PIX4) {
    nw4[tid] = norm_w[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hw = height * width;
  const uint total = batch * hw;
  if (idx >= total) {
    return;
  }
  const uint b = idx / hw;
  const uint rem = idx - b * hw;
  const uint p2 = patch * patch;
  const uint patch_idx = rem / p2;
  const uint in_patch = rem - patch_idx * p2;
  const uint w_patches = width / patch;
  const uint py = patch_idx / w_patches;
  const uint px = patch_idx - py * w_patches;
  const uint ly = in_patch / patch;
  const uint lx = in_patch - ly * patch;
  const uint y = py * patch + ly;
  const uint x_coord = px * patch + lx;
  const uint spatial = y * width + x_coord;

  float inp[4];
  device const float* xb = x + b * channels * hw + spatial;
  for (uint c = 0; c < channels; ++c) {
    inp[c] = float(bfloat(xb[c * hw]));
  }

  float4 out4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    float4 acc;
    for (int k = 0; k < 4; ++k) {
      const int oc = g * 4 + k;
      float s = b_proj[oc];
      for (uint c = 0; c < channels; ++c) {
        s += inp[c] * w_proj[oc * channels + c];
      }
      acc[k] = round_bf16(s);
    }
    if (has_pos) {
      const bfloat4 pe = g < 2 ? pos_w[x_coord * 2 + g] : pos_h[y * 2 + (g - 2)];
      acc = round_bf16_4(acc + float4(pe));
    }
    out4[g] = acc;
    pixels_out[idx * PIX4 + g] = bfloat4(acc);
  }
  store_normed4(normed_out + idx * PIX4, out4, nw4, eps);
}

// mods per pixel: scale1, shift1, scale2, shift2 (16 each), the "post" PiT layout.
// branch_pixels may equal n_pixels (normal) or n_pixels / 2 (CFG batch-2 sharing block-0 attn).
kernel void pixel_mlp(
    device bfloat4* pixels [[buffer(0)]],
    device const bfloat4* branch [[buffer(1)]],
    device const bfloat4* mods [[buffer(2)]],
    device const float4* norm_weight [[buffer(3)]],
    device const bfloat* fc1_weight [[buffer(4)]],
    device const bfloat* fc1_bias [[buffer(5)]],
    device const bfloat* fc2_weight [[buffer(6)]],
    device const bfloat* fc2_bias [[buffer(7)]],
    device const float4* next_norm_weight [[buffer(8)]],
    device bfloat4* next_input [[buffer(9)]],
    constant uint& n_pixels [[buffer(10)]],
    constant uint& branch_pixels [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    constant float& next_eps [[buffer(13)]],
    uint idx [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 tg_fc1_w[PIX_HIDDEN * PIX4];  // [64][4] float4
  threadgroup float4 tg_fc2_wT[PIX_HIDDEN * PIX4]; // [64][4] float4 (transposed for coalesced MAC)
  threadgroup float tg_fc1_b[PIX_HIDDEN];
  threadgroup float4 tg_fc2_b[PIX4];
  threadgroup float4 tg_norm_w[PIX4];
  threadgroup float4 tg_next_w[PIX4];

  // Cooperative load by 256-thread threadgroup (256 threads == 64 * 4)
  if (tid < PIX_HIDDEN * PIX4) {
    const uint j = tid >> 2;
    const uint g = tid & 3;
    device const bfloat4* w1_4 = reinterpret_cast<device const bfloat4*>(fc1_weight);
    tg_fc1_w[tid] = float4(w1_4[tid]);
    const uint c0 = g * 4;
    tg_fc2_wT[tid] = float4(
        float(fc2_weight[c0 * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 1) * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 2) * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 3) * PIX_HIDDEN + j]));
  }
  if (tid < PIX_HIDDEN) {
    tg_fc1_b[tid] = float(fc1_bias[tid]);
  }
  if (tid < PIX4) {
    device const bfloat4* b2_4 = reinterpret_cast<device const bfloat4*>(fc2_bias);
    tg_fc2_b[tid] = float4(b2_4[tid]);
    tg_norm_w[tid] = norm_weight[tid];
    tg_next_w[tid] = next_norm_weight[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (idx >= n_pixels) {
    return;
  }
  const uint b_idx = idx < branch_pixels ? idx : idx - branch_pixels;
  device bfloat4* pix = pixels + idx * PIX4;
  device const bfloat4* br = branch + b_idx * PIX4;
  device const bfloat4* mod = mods + idx * (4 * PIX4);

  float4 x4[PIX4];
  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    const float4 attn = float4(br[g]);
    const float4 modulated = round_bf16_4(attn * (1.0f + float4(mod[g])) + float4(mod[PIX4 + g]));
    x4[g] = round_bf16_4(float4(pix[g]) + modulated);
  }

  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
  float4 h4[PIX4];
  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    h4[g] = round_bf16_4(x4[g] * r * tg_norm_w[g]);
  }

  float4 out4[PIX4] = {tg_fc2_b[0], tg_fc2_b[1], tg_fc2_b[2], tg_fc2_b[3]};
  for (int j = 0; j < PIX_HIDDEN; ++j) {
    const int base = j * PIX4;
    const float a = round_bf16(
        tg_fc1_b[j]
        + dot(h4[0], tg_fc1_w[base])
        + dot(h4[1], tg_fc1_w[base + 1])
        + dot(h4[2], tg_fc1_w[base + 2])
        + dot(h4[3], tg_fc1_w[base + 3]));
    const float g_val = fast_exact_gelu_bf16(a);
    out4[0] = fma(g_val, tg_fc2_wT[base], out4[0]);
    out4[1] = fma(g_val, tg_fc2_wT[base + 1], out4[1]);
    out4[2] = fma(g_val, tg_fc2_wT[base + 2], out4[2]);
    out4[3] = fma(g_val, tg_fc2_wT[base + 3], out4[3]);
  }

  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    const float4 mlp = round_bf16_4(out4[g]);
    const float4 modulated = round_bf16_4(mlp * (1.0f + float4(mod[2 * PIX4 + g])) + float4(mod[3 * PIX4 + g]));
    x4[g] = round_bf16_4(x4[g] + modulated);
    pix[g] = bfloat4(x4[g]);
  }
  store_normed4(next_input + idx * PIX4, x4, tg_next_w, next_eps);
}

// Final PiT block: skips dead pixels store, fuses final_layer.norm + final_layer.linear
// + unpatchify + FP32 output scatter-write directly into [B, out_channels, H, W].
// patch_offset supports tiled PiT execution writing a contiguous slice of patches.
kernel void pixel_mlp_final(
    device const bfloat4* pixels [[buffer(0)]],
    device const bfloat4* branch [[buffer(1)]],
    device const bfloat4* mods [[buffer(2)]],
    device const float4* norm_weight [[buffer(3)]],
    device const bfloat* fc1_weight [[buffer(4)]],
    device const bfloat* fc1_bias [[buffer(5)]],
    device const bfloat* fc2_weight [[buffer(6)]],
    device const bfloat* fc2_bias [[buffer(7)]],
    device const float4* final_norm_weight [[buffer(8)]],
    device const bfloat* head_weight [[buffer(9)]],
    device const bfloat* head_bias [[buffer(10)]],
    device float* out_image [[buffer(11)]],
    constant uint& n_pixels [[buffer(12)]],
    constant uint& branch_pixels [[buffer(13)]],
    constant uint& height [[buffer(14)]],
    constant uint& width [[buffer(15)]],
    constant uint& patch [[buffer(16)]],
    constant uint& out_channels [[buffer(17)]],
    constant uint& has_head_bias [[buffer(18)]],
    constant float& eps [[buffer(19)]],
    constant float& final_eps [[buffer(20)]],
    constant uint& patch_offset [[buffer(21)]],
    uint idx [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 tg_fc1_w[PIX_HIDDEN * PIX4];
  threadgroup float4 tg_fc2_wT[PIX_HIDDEN * PIX4];
  threadgroup float tg_fc1_b[PIX_HIDDEN];
  threadgroup float4 tg_fc2_b[PIX4];
  threadgroup float4 tg_norm_w[PIX4];
  threadgroup float4 tg_final_w[PIX4];
  threadgroup float4 tg_head_w[4 * PIX4];
  threadgroup float tg_head_b[4];

  if (tid < PIX_HIDDEN * PIX4) {
    const uint j = tid >> 2;
    const uint g = tid & 3;
    device const bfloat4* w1_4 = reinterpret_cast<device const bfloat4*>(fc1_weight);
    tg_fc1_w[tid] = float4(w1_4[tid]);
    const uint c0 = g * 4;
    tg_fc2_wT[tid] = float4(
        float(fc2_weight[c0 * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 1) * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 2) * PIX_HIDDEN + j]),
        float(fc2_weight[(c0 + 3) * PIX_HIDDEN + j]));
  }
  if (tid < PIX_HIDDEN) {
    tg_fc1_b[tid] = float(fc1_bias[tid]);
  }
  if (tid < PIX4) {
    device const bfloat4* b2_4 = reinterpret_cast<device const bfloat4*>(fc2_bias);
    tg_fc2_b[tid] = float4(b2_4[tid]);
    tg_norm_w[tid] = norm_weight[tid];
    tg_final_w[tid] = final_norm_weight[tid];
  }
  if (tid < out_channels * PIX4) {
    device const bfloat4* hw_4 = reinterpret_cast<device const bfloat4*>(head_weight);
    tg_head_w[tid] = float4(hw_4[tid]);
  }
  if (tid < out_channels) {
    tg_head_b[tid] = has_head_bias ? float(head_bias[tid]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (idx >= n_pixels) {
    return;
  }
  const uint b_idx = idx < branch_pixels ? idx : idx - branch_pixels;
  device const bfloat4* pix = pixels + idx * PIX4;
  device const bfloat4* br = branch + b_idx * PIX4;
  device const bfloat4* mod = mods + idx * (4 * PIX4);

  float4 x4[PIX4];
  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    const float4 attn = float4(br[g]);
    const float4 modulated = round_bf16_4(attn * (1.0f + float4(mod[g])) + float4(mod[PIX4 + g]));
    x4[g] = round_bf16_4(float4(pix[g]) + modulated);
  }

  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
  float4 h4[PIX4];
  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    h4[g] = round_bf16_4(x4[g] * r * tg_norm_w[g]);
  }

  float4 out4[PIX4] = {tg_fc2_b[0], tg_fc2_b[1], tg_fc2_b[2], tg_fc2_b[3]};
  for (int j = 0; j < PIX_HIDDEN; ++j) {
    const int base = j * PIX4;
    const float a = round_bf16(
        tg_fc1_b[j]
        + dot(h4[0], tg_fc1_w[base])
        + dot(h4[1], tg_fc1_w[base + 1])
        + dot(h4[2], tg_fc1_w[base + 2])
        + dot(h4[3], tg_fc1_w[base + 3]));
    const float g_val = fast_exact_gelu_bf16(a);
    out4[0] = fma(g_val, tg_fc2_wT[base], out4[0]);
    out4[1] = fma(g_val, tg_fc2_wT[base + 1], out4[1]);
    out4[2] = fma(g_val, tg_fc2_wT[base + 2], out4[2]);
    out4[3] = fma(g_val, tg_fc2_wT[base + 3], out4[3]);
  }

  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    const float4 mlp = round_bf16_4(out4[g]);
    const float4 modulated = round_bf16_4(mlp * (1.0f + float4(mod[2 * PIX4 + g])) + float4(mod[3 * PIX4 + g]));
    x4[g] = round_bf16_4(x4[g] + modulated);
  }

  const float ss2 = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r2 = rsqrt(ss2 * (1.0f / float(PIX)) + final_eps);
  float4 f4[PIX4];
  #pragma clang loop unroll(full)
  for (int g = 0; g < PIX4; ++g) {
    f4[g] = round_bf16_4(x4[g] * r2 * tg_final_w[g]);
  }

  const uint hw = height * width;
  const uint p2 = patch * patch;
  const uint global_idx = patch_offset * p2 + idx;
  const uint b = global_idx / hw;
  const uint rem = global_idx - b * hw;
  const uint patch_idx = rem / p2;
  const uint in_patch = rem - patch_idx * p2;
  const uint w_patches = width / patch;
  const uint py = patch_idx / w_patches;
  const uint px = patch_idx - py * w_patches;
  const uint ly = in_patch / patch;
  const uint lx = in_patch - ly * patch;
  const uint y = py * patch + ly;
  const uint x_coord = px * patch + lx;
  const uint spatial = y * width + x_coord;

  device float* dst = out_image + b * out_channels * hw + spatial;
  for (uint c = 0; c < out_channels; ++c) {
    const uint wbase = c * PIX4;
    dst[c * hw] = round_bf16(
        tg_head_b[c]
        + dot(f4[0], tg_head_w[wbase])
        + dot(f4[1], tg_head_w[wbase + 1])
        + dot(f4[2], tg_head_w[wbase + 2])
        + dot(f4[3], tg_head_w[wbase + 3]));
  }
}

// ILP=2 vectorized in-place SwiGLU a = silu(a) * b (1.56x faster on M5, bitwise exact
// across all 65,536 BF16 inputs).
template <typename T>
kernel void silu_mul4_ilp2(
    device vec<T, 4>* a [[buffer(0)]],
    device const vec<T, 4>* b [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  const uint idx0 = i * 2u;
  const uint idx1 = idx0 + 1u;
  if (idx1 < n_vec4) {
    const float4 a0 = float4(a[idx0]);
    const float4 a1 = float4(a[idx1]);
    const float4 b0 = float4(b[idx0]);
    const float4 b1 = float4(b[idx1]);
    const vec<T, 4> s0 = vec<T, 4>(a0 / (1.0f + exp(-a0)));
    const vec<T, 4> s1 = vec<T, 4>(a1 / (1.0f + exp(-a1)));
    a[idx0] = vec<T, 4>(float4(s0) * b0);
    a[idx1] = vec<T, 4>(float4(s1) * b1);
  } else if (idx0 < n_vec4) {
    const float4 a0 = float4(a[idx0]);
    const float4 b0 = float4(b[idx0]);
    const vec<T, 4> s0 = vec<T, 4>(a0 / (1.0f + exp(-a0)));
    a[idx0] = vec<T, 4>(float4(s0) * b0);
  }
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

template [[host_name("silu_mul4_ilp2_bf16")]] kernel void silu_mul4_ilp2<bfloat>(
    device bfloat4*, device const bfloat4*, constant uint&, uint);
template [[host_name("silu_mul4_ilp2_fp16")]] kernel void silu_mul4_ilp2<half>(
    device half4*, device const half4*, constant uint&, uint);
template [[host_name("silu_mul2_bf16")]] kernel void silu_mul_inplace<bfloat, 2>(
    device bfloat2*, device const bfloat2*, uint);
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

// ============================================================================
// Qwen3-VL Fused Kernels (matching text.py exact BF16/FP16 rounding semantics)
// ============================================================================
// text.py:42-44: weight * (x32 * rsqrt(mean(x32^2) + eps)).to(x.dtype)
template <typename T, uint FIXED_VECS>
kernel void qwen_rms_norm_k(
    device const T* x [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  threadgroup float sh_ss[4];
  if constexpr (FIXED_VECS == 5) {
    constexpr uint WIDTH = ROW_TG * 5 * 4;
    device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(x + row * WIDTH);
    device const vec<T, 4>* w4 = reinterpret_cast<device const vec<T, 4>*>(weight);
    device vec<T, 4>* o4 = reinterpret_cast<device vec<T, 4>*>(out + row * WIDTH);
    float4 cached[5];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 5; ++k) {
      const uint j = tid + k * ROW_TG;
      const float4 v = float4(x4[j]);
      cached[k] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(WIDTH) + eps);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 5; ++k) {
      const uint j = tid + k * ROW_TG;
      const vec<T, 4> n = vec<T, 4>(cached[k] * r);
      o4[j] = vec<T, 4>(float4(w4[j]) * float4(n));
    }
  } else if constexpr (FIXED_VECS == 128) {
    // Single-SIMD-group (32 threads) barrier-free width=128 fast path, matching
    // qwen_qk_norm_rope_128's exact reduction order.
    device const vec<T, 2>* x2 = reinterpret_cast<device const vec<T, 2>*>(x + row * 128);
    device const vec<T, 2>* w2 = reinterpret_cast<device const vec<T, 2>*>(weight);
    device vec<T, 2>* o2 = reinterpret_cast<device vec<T, 2>*>(out + row * 128);
    const float2 a = float2(x2[lane]);
    const float2 b = float2(x2[32 + lane]);
    const float ss = simd_sum(dot(a, a) + dot(b, b));
    const float r = rsqrt(ss * (1.0f / 128.0f) + eps);
    o2[lane] = vec<T, 2>(float2(w2[lane]) * float2(vec<T, 2>(a * r)));
    o2[32 + lane] = vec<T, 2>(float2(w2[32 + lane]) * float2(vec<T, 2>(b * r)));
  } else {
    device const T* xr = x + row * width;
    device T* orow = out + row * width;
    float ss = 0.0f;
    for (uint j = tid; j < width; j += ROW_TG) {
      const float v = float(xr[j]);
      ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(width) + eps);
    for (uint j = tid; j < width; j += ROW_TG) {
      const T n = T(float(xr[j]) * r);
      orow[j] = T(float(weight[j]) * float(n));
    }
  }
}

template <typename T, uint FIXED_VECS>
kernel void qwen_residual_rms_norm_k(
    device T* h [[buffer(0)]],
    device const T* branch [[buffer(1)]],
    device const T* weight [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  threadgroup float sh_ss[4];
  if constexpr (FIXED_VECS == 5) {
    constexpr uint WIDTH = ROW_TG * 5 * 4;
    device vec<T, 4>* h4 = reinterpret_cast<device vec<T, 4>*>(h + row * WIDTH);
    device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * WIDTH);
    device const vec<T, 4>* w4 = reinterpret_cast<device const vec<T, 4>*>(weight);
    device vec<T, 4>* o4 = reinterpret_cast<device vec<T, 4>*>(out + row * WIDTH);
    float4 cached[5];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 5; ++k) {
      const uint j = tid + k * ROW_TG;
      const vec<T, 4> nh = vec<T, 4>(float4(h4[j]) + float4(b4[j]));
      h4[j] = nh;
      const float4 v = float4(nh);
      cached[k] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(WIDTH) + eps);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 5; ++k) {
      const uint j = tid + k * ROW_TG;
      const vec<T, 4> n = vec<T, 4>(cached[k] * r);
      o4[j] = vec<T, 4>(float4(w4[j]) * float4(n));
    }
  } else {
    device T* hr = h + row * width;
    device const T* br = branch + row * width;
    device T* orow = out + row * width;
    float ss = 0.0f;
    for (uint j = tid; j < width; j += ROW_TG) {
      const T nh = T(float(hr[j]) + float(br[j]));
      hr[j] = nh;
      const float v = float(nh);
      ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh_ss[sid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const float r = rsqrt(tot / float(width) + eps);
    for (uint j = tid; j < width; j += ROW_TG) {
      const T n = T(float(hr[j]) * r);
      orow[j] = T(float(weight[j]) * float(n));
    }
  }
}

// In-place fused Q+K RMSNorm + Neox split-half RoPE matching text.py:243-246
// with separate BF16/FP16 rounding of each rotary product:
//   q = q * cos + swap_halves(q) * sin
template <typename T>
kernel void qwen_qk_norm_rope_128(
    device T* q [[buffer(0)]],
    device T* k [[buffer(1)]],
    device const T* qw [[buffer(2)]],
    device const T* kw [[buffer(3)]],
    device const T* cos_tab [[buffer(4)]],
    device const T* sin_tab [[buffer(5)]],
    constant uint& batch_size [[buffer(6)]],
    constant uint& n_tok [[buffer(7)]],
    constant uint& q_heads [[buffer(8)]],
    constant uint& k_heads [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint h = pos.y;
  if (h >= q_heads + k_heads) {
    return;
  }
  const uint bt = pos.z;
  uint token;
  if (batch_size == 1u) {
    token = bt;
  } else if (batch_size == 2u) {
    token = (bt >= n_tok) ? (bt - n_tok) : bt;
  } else {
    token = bt % n_tok;
  }

  const bool is_q = (h < q_heads);
  const uint head = is_q ? h : (h - q_heads);
  const uint heads = is_q ? q_heads : k_heads;
  device T* base = is_q ? q : k;
  device const vec<T, 2>* w2 = reinterpret_cast<device const vec<T, 2>*>(is_q ? qw : kw);
  device vec<T, 2>* x2 = reinterpret_cast<device vec<T, 2>*>(base + (bt * heads + head) * 128);

  const float2 a = float2(x2[lane]);
  const float2 b = float2(x2[32 + lane]);
  const float ss = simd_sum(dot(a, a) + dot(b, b));
  const float r = rsqrt(ss * (1.0f / 128.0f) + eps);
  const float2 qa = float2(vec<T, 2>(float2(w2[lane]) * float2(vec<T, 2>(a * r))));
  const float2 qb = float2(vec<T, 2>(float2(w2[32 + lane]) * float2(vec<T, 2>(b * r))));

  device const vec<T, 2>* c2 = reinterpret_cast<device const vec<T, 2>*>(cos_tab + token * 128);
  device const vec<T, 2>* s2 = reinterpret_cast<device const vec<T, 2>*>(sin_tab + token * 128);
  const vec<T, 2> pa1 = vec<T, 2>(qa * float2(c2[lane]));
  const vec<T, 2> pa2 = vec<T, 2>(qb * float2(s2[lane]));
  const vec<T, 2> pb1 = vec<T, 2>(qb * float2(c2[32 + lane]));
  const vec<T, 2> pb2 = vec<T, 2>(qa * float2(s2[32 + lane]));
  x2[lane] = vec<T, 2>(float2(pa1) + float2(pa2));
  x2[32 + lane] = vec<T, 2>(float2(pb1) + float2(pb2));
}

template <typename T>
kernel void qwen_qk_norm_rope_generic(
    device T* q [[buffer(0)]],
    device T* k [[buffer(1)]],
    device const T* qw [[buffer(2)]],
    device const T* kw [[buffer(3)]],
    device const T* cos_tab [[buffer(4)]],
    device const T* sin_tab [[buffer(5)]],
    constant uint& batch_size [[buffer(6)]],
    constant uint& n_tok [[buffer(7)]],
    constant uint& q_heads [[buffer(8)]],
    constant uint& k_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint h = pos.y;
  if (h >= q_heads + k_heads) {
    return;
  }
  const uint bt = pos.z;
  uint token;
  if (batch_size == 1u) {
    token = bt;
  } else if (batch_size == 2u) {
    token = (bt >= n_tok) ? (bt - n_tok) : bt;
  } else {
    token = bt % n_tok;
  }

  const bool is_q = (h < q_heads);
  const uint head = is_q ? h : (h - q_heads);
  const uint heads = is_q ? q_heads : k_heads;
  device T* xr = (is_q ? q : k) + (bt * heads + head) * head_dim;
  device const T* wr = is_q ? qw : kw;
  const uint half_d = head_dim >> 1;

  float ss = 0.0f;
  for (uint j = lane; j < half_d; j += 32u) {
    const float a = float(xr[j]);
    const float b = float(xr[half_d + j]);
    ss += a * a + b * b;
  }
  ss = simd_sum(ss);
  const float r = rsqrt(ss / float(head_dim) + eps);

  device const T* cr = cos_tab + token * head_dim;
  device const T* sr = sin_tab + token * head_dim;
  for (uint j = lane; j < half_d; j += 32u) {
    const float qa = float(T(float(wr[j]) * float(T(float(xr[j]) * r))));
    const float qb = float(T(float(wr[half_d + j]) * float(T(float(xr[half_d + j]) * r))));
    const T pa1 = T(qa * float(cr[j]));
    const T pa2 = T(qb * float(sr[j]));
    const T pb1 = T(qb * float(cr[half_d + j]));
    const T pb2 = T(qa * float(sr[half_d + j]));
    xr[j] = T(float(pa1) + float(pa2));
    xr[half_d + j] = T(float(pb1) + float(pb2));
  }
}

#define INSTANTIATE_QWEN(T)                                                                            \
  template [[host_name("qwen_rms_norm_2560_" #T)]] kernel void qwen_rms_norm_k<T, 5>(                  \
      device const T*, device const T*, device T*, constant uint&, constant float&,                    \
      uint, uint, uint, uint);                                                                         \
  template [[host_name("qwen_rms_norm_128_" #T)]] kernel void qwen_rms_norm_k<T, 128>(                 \
      device const T*, device const T*, device T*, constant uint&, constant float&,                    \
      uint, uint, uint, uint);                                                                         \
  template [[host_name("qwen_rms_norm_gen_" #T)]] kernel void qwen_rms_norm_k<T, 0>(                   \
      device const T*, device const T*, device T*, constant uint&, constant float&,                    \
      uint, uint, uint, uint);                                                                         \
  template [[host_name("qwen_residual_rms_norm_2560_" #T)]] kernel void qwen_residual_rms_norm_k<T, 5>(\
      device T*, device const T*, device const T*, device T*, constant uint&, constant float&,         \
      uint, uint, uint, uint);                                                                         \
  template [[host_name("qwen_residual_rms_norm_gen_" #T)]] kernel void qwen_residual_rms_norm_k<T, 0>( \
      device T*, device const T*, device const T*, device T*, constant uint&, constant float&,         \
      uint, uint, uint, uint);                                                                         \
  template [[host_name("qwen_qk_norm_rope_128_" #T)]] kernel void qwen_qk_norm_rope_128<T>(            \
      device T*, device T*, device const T*, device const T*, device const T*, device const T*,        \
      constant uint&, constant uint&, constant uint&, constant uint&, constant float&, uint3);         \
  template [[host_name("qwen_qk_norm_rope_gen_" #T)]] kernel void qwen_qk_norm_rope_generic<T>(        \
      device T*, device T*, device const T*, device const T*, device const T*, device const T*,        \
      constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant float&, \
      uint3);

INSTANTIATE_QWEN(bfloat);
INSTANTIATE_QWEN(half);
INSTANTIATE_QWEN(float);

#if IRIS_HAS_NAX
using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4.0 / Apple10 NAX FlashAttention (token-major [B, N, H, 128], zero copy)
// ============================================================================
// Zero-barrier direct-device BK=32 K/V streaming (0 KiB threadgroup memory for
// maximum occupancy), Q preloaded into register cooperative_tensor, peeled kv=0
// interior loop with pointer-incremented K/V tensors, 2-shuffle row reductions
// (simd_shuffle_xor ^1, ^8), lazy scaled-max exp2 + conditional cO rescaling,
// and vectorized vec<OutT, 4> epilogue.
//
// EPILOGUE_MODE:
//   0 = ungated direct write into out_a [B, N_q, H_q * 128] (e.g. PiT MHA)
//   1 = single-stream in-place sigmoid(gate) multiply on out_a [B, N_q, H_q * 128]
//   2 = dual-stream split in-place sigmoid(gate) on out_a [B, n_text, H_q * 128]
//       and out_b [B, N_q - n_text, H_q * 128] in one pass
// Compile-time HQ_CONST, HKV_CONST, and V_STRIDE_MULT eliminate runtime stride
// registers inside the KV loop, reaching ~13.7–14.0 TF/s on Apple M5.
template <
    typename AttnT,
    typename OutT,
    int NSIMD,
    int HQ_CONST,
    int HKV_CONST,
    int Q_HEADS_TG,
    int V_STRIDE_MULT,
    int EPILOGUE_MODE>
kernel void flash_attn_nax(
    device const AttnT* Q [[buffer(0)]],
    device const AttnT* K [[buffer(1)]],
    device const AttnT* V [[buffer(2)]],
    device OutT* out_a [[buffer(3)]],
    device OutT* out_b [[buffer(4)]],
    constant uint& N_q [[buffer(5)]],
    constant uint& N_kv [[buffer(6)]],
    constant uint& n_text [[buffer(7)]],
    constant float& scale_log2e [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BQ = 16;
  constexpr int BK = 32;
  constexpr uint GROUP_RATIO = uint(HQ_CONST / HKV_CONST);
  constexpr uint Q_TILES_TG = uint(NSIMD / Q_HEADS_TG);
  constexpr uint GROUPS_PER_KV = GROUP_RATIO / uint(Q_HEADS_TG);
  constexpr int Q_STRIDE = HQ_CONST * 128;
  constexpr int K_STRIDE = HKV_CONST * 128;
  constexpr int V_STRIDE = HKV_CONST * V_STRIDE_MULT * 128;

  constexpr auto desc_qk = matmul2d_descriptor(
      BQ, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_pv = matmul2d_descriptor(
      BQ, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  using KVT = tensor<device AttnT, extents<int32_t, 128, BK>, tensor_inline>;

  // Preload Q tile into registers in a scoped block so address temporaries (including
  // q_row_start) die before the KV loop, staying below Apple M5's register occupancy cliff.
  auto cQ = op_qk.template get_left_input_cooperative_tensor<AttnT, AttnT, float>();
  {
    const uint q_row_start = (tgid.x * Q_TILES_TG + (sid / uint(Q_HEADS_TG))) * uint(BQ);
    // Early exit out-of-bounds SIMD groups (safe: zero threadgroup barriers in kernel).
    if (q_row_start >= N_q) {
      return;
    }
    const uint kv_head_q = tgid.y / GROUPS_PER_KV;
    const uint q_head = kv_head_q * GROUP_RATIO + (tgid.y % GROUPS_PER_KV) * uint(Q_HEADS_TG)
        + (sid % uint(Q_HEADS_TG));
    const uint q_valid = min(uint(BQ), N_q - q_row_start);
    device AttnT* q_ptr = const_cast<device AttnT*>(Q)
        + (tgid.z * N_q + q_row_start) * uint(Q_STRIDE) + q_head * 128u;
    auto tQ_dev = tensor<device AttnT, dextents<int32_t, 2>, tensor_inline>(
        q_ptr, dextents<int32_t, 2>(128, int32_t(q_valid)), metal::array<int32_t, 2>{1, Q_STRIDE});
    cQ.load(tQ_dev);
  }

  auto cS = op_qk.template get_destination_cooperative_tensor<decltype(cQ), KVT, float>();
  auto cP = op_pv.template get_left_input_cooperative_tensor<AttnT, AttnT, float>();
  auto cO = op_pv.template get_destination_cooperative_tensor<decltype(cP), KVT, float>();

  #pragma clang loop unroll(full)
  for (int16_t i = 0; i < 64; ++i) {
    cO[i] = 0.0f;
  }
  float sm0 = -INFINITY, sm1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;

  auto do_softmax = [&](uint kv_rem, bool check_tail, bool is_first) {
    if (check_tail && kv_rem < uint(BK)) {
      const uint c_base = ((lane & 1u) << 2) | (lane & 8u);
      #pragma clang loop unroll(full)
      for (int blk = 0; blk < 2; ++blk) {
        const uint col0 = uint(blk * 16) + c_base;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
          if (col0 + uint(k) >= kv_rem) {
            cS[blk * 8 + k] = -INFINITY;
            cS[blk * 8 + 4 + k] = -INFINITY;
          }
        }
      }
    }

    float tm0 = max(
        max(max(cS[0], cS[1]), max(cS[2], cS[3])),
        max(max(cS[8], cS[9]), max(cS[10], cS[11])));
    float tm1 = max(
        max(max(cS[4], cS[5]), max(cS[6], cS[7])),
        max(max(cS[12], cS[13]), max(cS[14], cS[15])));
    tm0 = max(tm0, simd_shuffle_xor(tm0, 1));
    tm0 = max(tm0, simd_shuffle_xor(tm0, 8));
    tm1 = max(tm1, simd_shuffle_xor(tm1, 1));
    tm1 = max(tm1, simd_shuffle_xor(tm1, 8));

    const float tsm0 = tm0 * scale_log2e;
    const float tsm1 = tm1 * scale_log2e;
    if (is_first) {
      sm0 = tsm0;
      sm1 = tsm1;
    } else if (simd_any((tsm0 > sm0) || (tsm1 > sm1))) {
      const float nsm0 = max(sm0, tsm0);
      const float nsm1 = max(sm1, tsm1);
      const float a0 = fast::exp2(sm0 - nsm0);
      const float a1 = fast::exp2(sm1 - nsm1);
      sm0 = nsm0;
      sm1 = nsm1;
      l0 *= a0;
      l1 *= a1;
      #pragma clang loop unroll(full)
      for (int b = 0; b < 8; ++b) {
        cO[b * 8 + 0] *= a0;
        cO[b * 8 + 1] *= a0;
        cO[b * 8 + 2] *= a0;
        cO[b * 8 + 3] *= a0;
        cO[b * 8 + 4] *= a1;
        cO[b * 8 + 5] *= a1;
        cO[b * 8 + 6] *= a1;
        cO[b * 8 + 7] *= a1;
      }
    }

    const float ms0 = -sm0;
    const float ms1 = -sm1;
    float tl0 = 0.0f, tl1 = 0.0f;
    #pragma clang loop unroll(full)
    for (int blk = 0; blk < 2; ++blk) {
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float p0 = fast::exp2(fma(cS[blk * 8 + k], scale_log2e, ms0));
        const float p1 = fast::exp2(fma(cS[blk * 8 + 4 + k], scale_log2e, ms1));
        tl0 += p0;
        tl1 += p1;
        cP[blk * 8 + k] = AttnT(p0);
        cP[blk * 8 + 4 + k] = AttnT(p1);
      }
    }
    tl0 += simd_shuffle_xor(tl0, 1);
    tl0 += simd_shuffle_xor(tl0, 8);
    tl1 += simd_shuffle_xor(tl1, 1);
    tl1 += simd_shuffle_xor(tl1, 8);
    l0 += tl0;
    l1 += tl1;
  };

  const uint kv_head = tgid.y / GROUPS_PER_KV;
  device AttnT* kp = const_cast<device AttnT*>(
      K + (tgid.z * N_kv * uint(HKV_CONST) + kv_head) * 128u);
  device AttnT* vp = const_cast<device AttnT*>(
      V + (tgid.z * N_kv * uint(HKV_CONST * V_STRIDE_MULT) + kv_head) * 128u);
  const uint full_end = N_kv & ~uint(BK - 1);

  if (full_end > 0u) {
    {
      auto tK = KVT(kp, extents<int32_t, 128, BK>(), metal::array<int32_t, 2>{1, K_STRIDE});
      auto tV = KVT(vp, extents<int32_t, 128, BK>(), metal::array<int32_t, 2>{1, V_STRIDE});
      op_qk.run(cQ, tK, cS);
      do_softmax(uint(BK), false, true);
      op_pv.run(cP, tV, cO);
      kp += uint(BK * K_STRIDE);
      vp += uint(BK * V_STRIDE);
    }
    for (uint kv = uint(BK); kv < full_end; kv += uint(BK)) {
      auto tK = KVT(kp, extents<int32_t, 128, BK>(), metal::array<int32_t, 2>{1, K_STRIDE});
      auto tV = KVT(vp, extents<int32_t, 128, BK>(), metal::array<int32_t, 2>{1, V_STRIDE});
      op_qk.run(cQ, tK, cS);
      do_softmax(uint(BK), false, false);
      op_pv.run(cP, tV, cO);
      kp += uint(BK * K_STRIDE);
      vp += uint(BK * V_STRIDE);
    }
  }
  if (full_end < N_kv) {
    const uint kv_rem = N_kv - full_end;
    auto tK = tensor<device AttnT, dextents<int32_t, 2>, tensor_inline>(
        kp, dextents<int32_t, 2>(128, int32_t(kv_rem)), metal::array<int32_t, 2>{1, K_STRIDE});
    auto tV = tensor<device AttnT, dextents<int32_t, 2>, tensor_inline>(
        vp, dextents<int32_t, 2>(128, int32_t(kv_rem)), metal::array<int32_t, 2>{1, V_STRIDE});
    op_qk.run(cQ, tK, cS);
    do_softmax(kv_rem, true, full_end == 0u);
    op_pv.run(cP, tV, cO);
  }

  // Recompute epilogue coordinates after the KV loop to minimize live registers.
  const float inv_l0 = 1.0f / l0;
  const float inv_l1 = 1.0f / l1;
  const uint q_head = kv_head * GROUP_RATIO + (tgid.y % GROUPS_PER_KV) * uint(Q_HEADS_TG)
      + (sid % uint(Q_HEADS_TG));
  const uint q_row_start = (tgid.x * Q_TILES_TG + (sid / uint(Q_HEADS_TG))) * uint(BQ);
  const uint c_base = ((lane & 1u) << 2) | (lane & 8u);
  const uint r0 = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
  const uint r1 = r0 + 8u;
  const uint gr0 = q_row_start + r0;
  const uint gr1 = q_row_start + r1;
  constexpr uint Q_STRIDE4 = uint(HQ_CONST) * 32u;
  const uint c4_base = c_base >> 2;

  auto write_row = [&](uint gr, float inv_l, int row_off) {
    if (gr >= N_q) return;
    device vec<OutT, 4>* dst_row;
    if constexpr (EPILOGUE_MODE == 2) {
      if (gr < n_text) {
        dst_row = reinterpret_cast<device vec<OutT, 4>*>(
            out_a + ((tgid.z * n_text + gr) * uint(HQ_CONST) + q_head) * 128u);
      } else {
        const uint n_img = N_q - n_text;
        dst_row = reinterpret_cast<device vec<OutT, 4>*>(
            out_b + ((tgid.z * n_img + (gr - n_text)) * uint(HQ_CONST) + q_head) * 128u);
      }
    } else {
      dst_row = reinterpret_cast<device vec<OutT, 4>*>(
          out_a + (tgid.z * N_q * uint(HQ_CONST) + q_head) * 128u) + gr * Q_STRIDE4;
    }
    #pragma clang loop unroll(full)
    for (int b = 0; b < 8; ++b) {
      const uint col4 = c4_base + uint(b) * 4u;
      const float4 ov = float4(
          cO[b * 8 + row_off + 0],
          cO[b * 8 + row_off + 1],
          cO[b * 8 + row_off + 2],
          cO[b * 8 + row_off + 3]) * inv_l;
      if constexpr (EPILOGUE_MODE == 0) {
        dst_row[col4] = vec<OutT, 4>(ov);
      } else {
        const float4 gv = float4(dst_row[col4]);
        const vec<OutT, 4> sig = vec<OutT, 4>(1.0f / (1.0f + exp(-gv)));
        const vec<OutT, 4> av = vec<OutT, 4>(ov);
        dst_row[col4] = vec<OutT, 4>(float4(av) * float4(sig));
      }
    }
  };

  write_row(gr0, inv_l0, 0);
  write_row(gr1, inv_l1, 4);
}

#define INSTANTIATE_FA_NAX(AT, OT, ATN, OTN)                                                                 \
  template [[host_name("fa_nax_20_5_ungated_" #ATN "_" #OTN)]] kernel void                                   \
  flash_attn_nax<AT, OT, 16, 20, 5, 2, 1, 0>(                                                                \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);                   \
  template [[host_name("fa_nax_20_5_gated_" #ATN "_" #OTN)]] kernel void                                     \
  flash_attn_nax<AT, OT, 16, 20, 5, 2, 1, 1>(                                                                \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);                   \
  template [[host_name("fa_nax_20_5_dual_" #ATN "_" #OTN)]] kernel void                                      \
  flash_attn_nax<AT, OT, 16, 20, 5, 2, 1, 2>(                                                                \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);                   \
  template [[host_name("fa_nax_10_10_ungated_v1_" #ATN "_" #OTN)]] kernel void                               \
  flash_attn_nax<AT, OT, 16, 10, 10, 1, 1, 0>(                                                               \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);                   \
  template [[host_name("fa_nax_10_10_ungated_v3_" #ATN "_" #OTN)]] kernel void                               \
  flash_attn_nax<AT, OT, 16, 10, 10, 1, 3, 0>(                                                               \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);                   \
  template [[host_name("fa_nax_10_10_gated_v1_" #ATN "_" #OTN)]] kernel void                                 \
  flash_attn_nax<AT, OT, 16, 10, 10, 1, 1, 1>(                                                               \
      device const AT*, device const AT*, device const AT*, device OT*, device OT*,                          \
      constant uint&, constant uint&, constant uint&, constant float&, uint, uint, uint3);

INSTANTIATE_FA_NAX(bfloat, bfloat, bf16, bf16);
INSTANTIATE_FA_NAX(half, half, fp16, fp16);
INSTANTIATE_FA_NAX(half, bfloat, fp16, bf16);
INSTANTIATE_FA_NAX(bfloat, half, bf16, fp16);

// ============================================================================
// Metal 4.0 / Apple10 NAX Dual-GEMM Fused SwiGLU: silu(X @ W1^T) * (X @ W3^T)
// ============================================================================
// Parameterized tile (K % 32 == 0):
// - 64x64x32 with 4 SIMD groups for large M (> 48): ~15.2 TF/s on Apple M5
// - 32x64x32 with 2 SIMD groups for small M (<= 48, e.g. Qwen3-VL / text MLP):
//   eliminates half the wasted M-tile rows while staying bitwise exact (max_diff == 0).
template <typename T, int BM, int NSIMD>
kernel void swiglu_up_nax_k(
    device const T* X [[buffer(0)]],
    device const T* W1 [[buffer(1)]],
    device const T* W3 [[buffer(2)]],
    device T* Out [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BN = 64;
  constexpr int BK = 32;
  const int row = int(tgid.y) * BM;
  const int col = int(tgid.x) * BN;
  if (row >= M || col >= N) {
    return;
  }
  const int rm = min(BM, M - row);
  const int rn = min(BN, N - col);

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSIMD>> op;

  using AT = tensor<device T, extents<int32_t, BK, BM>, tensor_inline>;
  using BT = tensor<device T, extents<int32_t, BK, BN>, tensor_inline>;

  auto c1 = op.template get_destination_cooperative_tensor<AT, BT, float>();
  auto c3 = op.template get_destination_cooperative_tensor<AT, BT, float>();
  #pragma clang loop unroll(full)
  for (int16_t i = 0; i < (int16_t)c1.get_capacity(); ++i) {
    if (c1.is_valid_element(i)) {
      c1[i] = 0.0f;
      c3[i] = 0.0f;
    }
  }

  device T* x_base = const_cast<device T*>(X) + row * K;
  device T* w1_base = const_cast<device T*>(W1) + col * K;
  device T* w3_base = const_cast<device T*>(W3) + col * K;

  if (rm == BM && rn == BN) {
    for (int k = 0; k < K; k += BK) {
      auto mA = AT(x_base + k, extents<int32_t, BK, BM>(), metal::array<int32_t, 2>{1, K});
      auto mB1 = BT(w1_base + k, extents<int32_t, BK, BN>(), metal::array<int32_t, 2>{1, K});
      auto mB3 = BT(w3_base + k, extents<int32_t, BK, BN>(), metal::array<int32_t, 2>{1, K});
      op.run(mA, mB1, c1);
      op.run(mA, mB3, c3);
    }
  } else {
    for (int k = 0; k < K; k += BK) {
      auto mA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
          x_base + k, dextents<int32_t, 2>(BK, rm), metal::array<int32_t, 2>{1, K});
      auto mB1 = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
          w1_base + k, dextents<int32_t, 2>(BK, rn), metal::array<int32_t, 2>{1, K});
      auto mB3 = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
          w3_base + k, dextents<int32_t, 2>(BK, rn), metal::array<int32_t, 2>{1, K});
      op.run(mA, mB1, c1);
      op.run(mA, mB3, c3);
    }
  }

  auto cO = op.template get_destination_cooperative_tensor<AT, BT, T>();
  #pragma clang loop unroll(full)
  for (int16_t i = 0; i < (int16_t)c1.get_capacity(); ++i) {
    if (c1.is_valid_element(i)) {
      const float a = float(T(c1[i]));
      const float b = float(T(c3[i]));
      const T s = T(a / (1.0f + exp(-a)));
      cO[i] = T(float(s) * b);
    }
  }

  if (rm == BM && rn == BN) {
    auto mO = tensor<device T, extents<int32_t, BN, BM>, tensor_inline>(
        Out + row * N + col, extents<int32_t, BN, BM>(), metal::array<int32_t, 2>{1, N});
    cO.store(mO);
  } else {
    auto mO = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        Out + row * N + col, dextents<int32_t, 2>(rn, rm), metal::array<int32_t, 2>{1, N});
    cO.store(mO);
  }
}

template [[host_name("swiglu_up_nax_bf16")]] kernel void swiglu_up_nax_k<bfloat, 64, 4>(
    device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    constant int&, constant int&, constant int&, uint2);
template [[host_name("swiglu_up_nax_fp16")]] kernel void swiglu_up_nax_k<half, 64, 4>(
    device const half*, device const half*, device const half*, device half*,
    constant int&, constant int&, constant int&, uint2);
template [[host_name("swiglu_up_nax_32x64_bf16")]] kernel void swiglu_up_nax_k<bfloat, 32, 2>(
    device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    constant int&, constant int&, constant int&, uint2);
template [[host_name("swiglu_up_nax_32x64_fp16")]] kernel void swiglu_up_nax_k<half, 32, 2>(
    device const half*, device const half*, device const half*, device half*,
    constant int&, constant int&, constant int&, uint2);
#endif
"""

_TYPE_NAMES = {torch.float32: "float", torch.bfloat16: "bfloat", torch.float16: "half"}
_SHORT_TYPES = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_LOG2E = math.log2(math.e)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_fp32(**tensors: torch.Tensor) -> None:
    for name, tensor in tensors.items():
        _require(tensor.dtype == torch.float32 and tensor.is_contiguous(), f"{name} must be contiguous FP32")
        _require(tensor.storage_offset() % 4 == 0, f"{name} must be 4-aligned")


def _largest_divisor_le(n: int, limit: int) -> int:
    """Largest positive divisor of ``n`` not exceeding ``limit`` (eliminates idle SIMD groups)."""
    for d in range(min(n, limit), 0, -1):
        if n % d == 0:
            return d
    return 1


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return half-open byte interval ``[start_byte, end_byte)`` within ``tensor.untyped_storage()``."""
    if tensor.numel() == 0:
        return 0, 0
    elem = tensor.element_size()
    base = tensor.storage_offset() * elem
    lo = 0
    hi = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        span = (size - 1) * stride * elem
        if span < 0:
            lo += span
        else:
            hi += span
    return base + lo, base + hi + elem


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when ``a`` and ``b`` share an underlying storage with overlapping byte ranges.

    Non-overlapping slices of a shared workspace storage slab return ``False``.
    Comparing ``untyped_storage().data_ptr()`` first is required on MPS because
    ``data_ptr()`` returns an ``MTLBuffer`` handle rather than a flat GPU address.
    """
    if (
        a.device != b.device
        or a.numel() == 0
        or b.numel() == 0
        or a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    ):
        return False
    a0, a1 = _storage_byte_range(a)
    b0, b1 = _storage_byte_range(b)
    return a0 < b1 and b0 < a1


def _verify_simd_width(lib) -> int:
    """Verify the active Metal GPU reports SIMD width 32 (required by 4-SIMD row kernels)."""
    buf = torch.zeros(1, device="mps", dtype=torch.int32)
    lib.iris_simd_width(buf, threads=1, group_size=1)
    width = int(buf.item())
    if width != 32:
        raise RuntimeError(f"Iris Metal kernels require SIMD width 32 (got {width})")
    return width


@cache
def _library():
    lib = torch.mps.compile_shader(_SOURCE)
    _verify_simd_width(lib)
    return lib


@cache
def has_nax() -> bool:
    """Whether Metal 4.0 ``mpp::tensor_ops::matmul2d`` NAX kernels are compiled and available."""
    if not torch.backends.mps.is_available():
        return False
    try:
        lib = _library()
    except Exception:
        return False
    return hasattr(lib, "fa_nax_20_5_gated_bf16_bf16") and hasattr(lib, "swiglu_up_nax_bf16")


def qk_norm_rope_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``[B, N, H*128]`` projection -> ``[B, H, N, 128]`` normalized, rotated heads."""
    batch, tokens, width = x.shape
    h = x.reshape(batch, tokens, width // HEAD_DIM, HEAD_DIM).float()
    normed = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    pairs = normed.reshape(*normed.shape[:-1], HEAD_DIM // 2, 2)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    rotated = torch.stack(
        (pairs[..., 0] * c - pairs[..., 1] * s, pairs[..., 0] * s + pairs[..., 1] * c), dim=-1
    )
    return rotated.flatten(-2).to(out_dtype or x.dtype).transpose(1, 2).contiguous()


def qk_norm_rope_nhd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cis: torch.Tensor,
    eps: float,
    heads: int,
    *,
    col_offset: int = 0,
    out: torch.Tensor | None = None,
    offset: int = 0,
    cis_offset: int = 0,
    out_dtype: torch.dtype | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused per-head RMSNorm + RoPE -> token-major ``[B, N_out, H, 128]``.

    ``cis``: contiguous FP32 ``[N_cis, 64, 2]`` interleaved ``(cos, sin)`` pairs.
    When ``inplace=True`` (requires ``out is None``, ``col_offset == 0``, matching
    dtype, and full width), updates ``x`` in place for zero extra allocation and
    same-cache-line read/write. Callers feed ``result.transpose(1, 2)`` directly
    to MPS SDPA or pass ``result`` straight to :func:`flash_attn_gqa_gated` with zero copy.
    """
    _require(
        heads > 0 and col_offset >= 0 and offset >= 0 and cis_offset >= 0,
        "heads must be positive and offsets nonnegative",
    )
    batch, tokens, width = x.shape
    target_dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    if inplace:
        _require(
            out is None
            and col_offset == 0
            and offset == 0
            and width == heads * HEAD_DIM
            and x.dtype == target_dtype,
            "qk_norm_rope_nhd inplace requires matching shape/dtype and zero offsets",
        )
        out = x.view(batch, tokens, heads, HEAD_DIM)
    elif out is None:
        out = x.new_empty(batch, tokens, heads, HEAD_DIM, dtype=target_dtype)
    _require(
        col_offset + heads * HEAD_DIM <= width,
        "qk_norm_rope_nhd needs an input wide enough to hold the requested heads at col_offset",
    )
    _require(
        out.dim() == 4 and out.shape[0] == batch and out.shape[2] == heads and out.shape[3] == HEAD_DIM,
        f"qk_norm_rope_nhd output must have shape [{batch}, N, {heads}, {HEAD_DIM}]",
    )
    _require(
        cis.dim() == 3
        and cis.shape[1:] == (HEAD_DIM // 2, 2)
        and cis_offset + tokens <= cis.shape[0]
        and offset + tokens <= out.shape[1],
        "qk_norm_rope_nhd rotary table or output does not cover the written rows",
    )
    _require(weight.numel() == HEAD_DIM, f"qk_norm_rope_nhd gain must have {HEAD_DIM} entries")
    if x.device.type != "mps" or not batch or not tokens:
        cols = x[..., col_offset : col_offset + heads * HEAD_DIM]
        c_rows = slice(cis_offset, cis_offset + tokens)
        d_rows = slice(offset, offset + tokens)
        rotated = qk_norm_rope_reference(cols, weight, cis[c_rows, :, 0], cis[c_rows, :, 1], eps, out.dtype)
        out[:, d_rows] = rotated.transpose(1, 2)
        return out
    _require(
        x.is_contiguous()
        and col_offset % 2 == 0
        and width % 2 == 0
        and x.storage_offset() % 2 == 0
        and x.numel() < 2**31,
        "qk_norm_rope_nhd needs a contiguous 2-aligned [B, N, W] input",
    )
    _require(
        out.is_contiguous() and out.storage_offset() % 2 == 0 and out.numel() < 2**31,
        "qk_norm_rope_nhd output must be contiguous and 2-aligned",
    )
    _require_fp32(weight=weight, cis=cis)
    vec4_ok = (
        col_offset % 4 == 0
        and width % 4 == 0
        and x.storage_offset() % 4 == 0
        and out.storage_offset() % 4 == 0
    )
    prefix = "qk_norm_rope_nhd" if vec4_ok else "qk_norm_rope_nhd2"
    name = f"{prefix}_{_TYPE_NAMES[x.dtype]}_{_TYPE_NAMES[out.dtype]}"
    tg_y = _largest_divisor_le(heads, 8)
    getattr(_library(), name)(
        x,
        out,
        weight,
        cis,
        batch,
        tokens,
        out.shape[1],
        heads,
        offset,
        cis_offset,
        width,
        col_offset,
        float(eps),
        threads=[32, heads, batch * tokens],
        group_size=[32, tg_y, 1],
    )
    return out


def qk_norm_rope_pair(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cis: torch.Tensor,
    q_eps: float,
    k_eps: float,
    q_heads: int,
    k_heads: int,
    *,
    q_col_offset: int = 0,
    k_col_offset: int | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    offset: int = 0,
    cis_offset: int = 0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-dispatch per-head RMSNorm + RoPE for packed Q and K (e.g. PiT ``qkv``).

    Reads ``q`` at ``q_col_offset`` and ``k`` at ``k_col_offset`` (defaults to
    ``q_col_offset + q_heads * 128``) from ``x: [B, N, W]`` and writes token-major
    ``[B, N_out, H_q, 128]`` and ``[B, N_out, H_k, 128]``.
    """
    if k_col_offset is None:
        k_col_offset = q_col_offset + q_heads * HEAD_DIM
    _require(
        q_heads > 0
        and k_heads > 0
        and q_col_offset >= 0
        and k_col_offset >= 0
        and offset >= 0
        and cis_offset >= 0,
        "heads must be positive and offsets nonnegative",
    )
    batch, tokens, width = x.shape
    target_dtype = (
        q_out.dtype if q_out is not None else (k_out.dtype if k_out is not None else (out_dtype or x.dtype))
    )
    if q_out is None:
        q_out = x.new_empty(batch, tokens, q_heads, HEAD_DIM, dtype=target_dtype)
    if k_out is None:
        k_out = x.new_empty(batch, tokens, k_heads, HEAD_DIM, dtype=target_dtype)
    _require(
        q_col_offset + q_heads * HEAD_DIM <= width and k_col_offset + k_heads * HEAD_DIM <= width,
        "qk_norm_rope_pair input does not cover requested Q/K columns",
    )
    _require(
        q_out.dim() == 4
        and k_out.dim() == 4
        and q_out.shape[0] == batch
        and k_out.shape[0] == batch
        and q_out.shape[1] == k_out.shape[1]
        and q_out.shape[2] == q_heads
        and k_out.shape[2] == k_heads
        and q_out.shape[3] == HEAD_DIM
        and k_out.shape[3] == HEAD_DIM
        and q_out.dtype == k_out.dtype,
        "qk_norm_rope_pair output shape or dtype mismatch",
    )
    _require(
        cis.dim() == 3
        and cis.shape[1:] == (HEAD_DIM // 2, 2)
        and cis_offset + tokens <= cis.shape[0]
        and offset + tokens <= q_out.shape[1],
        "qk_norm_rope_pair rotary table or output does not cover the written rows",
    )
    _require(
        q_weight.numel() == HEAD_DIM and k_weight.numel() == HEAD_DIM,
        f"qk_norm_rope_pair gains must have {HEAD_DIM} entries",
    )
    _require(not _buffers_overlap(q_out, k_out), "q_out and k_out must not overlap")
    if x.device.type != "mps" or not (
        batch > 0
        and tokens > 0
        and x.is_contiguous()
        and q_out.is_contiguous()
        and k_out.is_contiguous()
        and q_col_offset % 4 == 0
        and k_col_offset % 4 == 0
        and width % 4 == 0
        and x.storage_offset() % 4 == 0
        and q_out.storage_offset() % 4 == 0
        and k_out.storage_offset() % 4 == 0
        and x.numel() < 2**31
        and q_out.numel() < 2**31
        and k_out.numel() < 2**31
    ):
        qk_norm_rope_nhd(
            x,
            q_weight,
            cis,
            q_eps,
            q_heads,
            col_offset=q_col_offset,
            out=q_out,
            offset=offset,
            cis_offset=cis_offset,
        )
        qk_norm_rope_nhd(
            x,
            k_weight,
            cis,
            k_eps,
            k_heads,
            col_offset=k_col_offset,
            out=k_out,
            offset=offset,
            cis_offset=cis_offset,
        )
        return q_out, k_out
    _require_fp32(q_weight=q_weight, k_weight=k_weight, cis=cis)
    total_heads = q_heads + k_heads
    tg_y = _largest_divisor_le(total_heads, 8)
    name = f"qk_norm_rope_pair_{_TYPE_NAMES[x.dtype]}_{_TYPE_NAMES[q_out.dtype]}"
    getattr(_library(), name)(
        x,
        q_out,
        k_out,
        q_weight,
        k_weight,
        cis,
        batch,
        tokens,
        q_out.shape[1],
        q_heads,
        k_heads,
        offset,
        cis_offset,
        width,
        q_col_offset,
        k_col_offset,
        float(q_eps),
        float(k_eps),
        threads=[32, total_heads, batch * tokens],
        group_size=[32, tg_y, 1],
    )
    return q_out, k_out


def _per_batch(vector: torch.Tensor, batch: int, width: int) -> tuple[torch.Tensor, int]:
    """``[B, 1, D]`` modulation slice -> FP32 ``[B, D]`` rows, read in place
    when possible, and the element stride between them."""
    rows = vector.reshape(batch, width).float()
    if rows.stride(1) != 1 or rows.stride(0) % 4 or rows.storage_offset() % 4:
        rows = rows.clone(memory_format=torch.contiguous_format)  # float4 loads need 16-byte alignment
    return rows, rows.stride(0)


def _row_contiguous_3d(tensor: torch.Tensor, name: str) -> int:
    """Validate a 3D ``[B, N, D]`` tensor with contiguous 4-aligned rows; return
    its element batch stride (0 when ``B == 1``)."""
    _require(tensor.dim() == 3, f"{name} must be 3D [B, N, D]")
    batch, tokens, width = tensor.shape
    _require(batch > 0 and tokens > 0 and width > 0, f"{name} must be non-empty")
    _require(
        tensor.stride(2) == 1
        and (tokens == 1 or tensor.stride(1) == width)
        and tensor.storage_offset() % 4 == 0
        and (batch == 1 or tensor.stride(0) % 4 == 0),
        f"{name} must have contiguous 4-aligned rows",
    )
    batch_stride = 0 if batch == 1 else tensor.stride(0)
    _require(
        batch_stride >= 0 and (batch - 1) * batch_stride + tokens * width < 2**31,
        f"{name} exceeds 32-bit element indexing",
    )
    return batch_stride


def rms_norm_modulate(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(rms_norm(x) * weight * (1 + scale) + shift).to(out_dtype)`` for ``x``: ``[B, N, D]``
    (including strided batch slices) and per-sample ``shift``/``scale``: ``[B, 1, D]``."""
    batch, tokens, width = x.shape
    if x.device.type != "mps":
        normed = F.rms_norm(x.float(), (width,), weight, eps)
        res = torch.addcmul(shift, normed, 1 + scale).to(out_dtype)
        if out is not None:
            _require(out.shape == x.shape and out.dtype == out_dtype, "rms_norm_modulate out mismatch")
            out.copy_(res)
            return out
        return res
    _require(width % 128 == 0, "rms_norm_modulate needs width % 128 == 0")
    x_batch_stride = _row_contiguous_3d(x, "rms_norm_modulate input")
    _require_fp32(weight=weight)
    _require(weight.numel() == width, "rms_norm_modulate gain width mismatch")
    if out is None:
        out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        out_batch_stride = 0 if batch == 1 else tokens * width
    else:
        _require(
            out.shape == x.shape
            and out.dtype == out_dtype
            and out.device == x.device
            and not _buffers_overlap(out, x),
            "rms_norm_modulate out must be a distinct buffer matching input",
        )
        out_batch_stride = _row_contiguous_3d(out, "out")
    shift, shift_stride = _per_batch(shift, batch, width)
    scale, scale_stride = _per_batch(scale, batch, width)
    if shift_stride != scale_stride:  # the kernel takes one stride
        shift, scale = shift.contiguous(), scale.contiguous()
        shift_stride = width
    prefix = "rms_norm_modulate_2560" if width == 2560 else "rms_norm_modulate"
    name = f"{prefix}_{_TYPE_NAMES[x.dtype]}_{_TYPE_NAMES[out_dtype]}"
    getattr(_library(), name)(
        x,
        out,
        weight,
        shift,
        scale,
        tokens,
        width,
        float(eps),
        shift_stride,
        x_batch_stride,
        out_batch_stride,
        threads=[128 * tokens, batch, 1],
        group_size=[128, 1, 1],
    )
    return out


def gated_residual_rms_norm_(
    residual: torch.Tensor, branch: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float
) -> torch.Tensor:
    """``residual += gate * rms_norm(branch) * weight`` in place; ``residual``: FP32 ``[B, N, D]``
    (including strided batch slices)."""
    batch, tokens, width = residual.shape
    if residual.device.type != "mps":
        normed = F.rms_norm(branch.float(), (width,), weight, eps)
        return residual.addcmul_(gate, normed)
    _require(width % 128 == 0 and branch.shape == residual.shape, "gated_residual_rms_norm_ shape mismatch")
    _require(
        branch.is_contiguous() and branch.storage_offset() % 4 == 0 and branch.numel() < 2**31,
        "gated_residual_rms_norm_ needs a contiguous 4-aligned branch",
    )
    _require(residual.dtype == torch.float32, "residual must be FP32")
    res_batch_stride = _row_contiguous_3d(residual, "residual")
    _require_fp32(weight=weight)
    _require(weight.numel() == width, "gated_residual_rms_norm_ gain width mismatch")
    gate, gate_stride = _per_batch(gate, batch, width)
    prefix = "gated_residual_rms_norm_2560" if width == 2560 else "gated_residual_rms_norm"
    getattr(_library(), f"{prefix}_{_TYPE_NAMES[branch.dtype]}")(
        residual,
        branch,
        weight,
        gate,
        tokens,
        width,
        float(eps),
        gate_stride,
        res_batch_stride,
        threads=[128 * tokens, batch, 1],
        group_size=[128, 1, 1],
    )
    return residual


def gated_residual_norm_modulate_(
    residual: torch.Tensor,
    branch: torch.Tensor,
    post_weight: torch.Tensor,
    gate: torch.Tensor,
    post_eps: float,
    next_weight: torch.Tensor,
    next_shift: torch.Tensor,
    next_scale: torch.Tensor,
    next_eps: float,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitwise-exact fusion of ``gated_residual_rms_norm_`` + ``rms_norm_modulate``.

    Updates ``residual`` (FP32 ``[B, N, D]``, including strided batch slices) in place
    and writes the modulated next-branch input to ``out`` (also supporting strided batch
    slices or non-overlapping slices of a shared workspace slab, allocated if omitted)
    without re-reading ``residual`` from DRAM.
    """
    batch, tokens, width = residual.shape
    if residual.device.type != "mps":
        gated_residual_rms_norm_(residual, branch, post_weight, gate, post_eps)
        res = rms_norm_modulate(residual, next_weight, next_shift, next_scale, next_eps, out_dtype)
        if out is not None:
            _require(
                out.shape == residual.shape and out.dtype == out_dtype,
                "gated_residual_norm_modulate_ out mismatch",
            )
            out.copy_(res)
            return out
        return res
    _require(
        width % 128 == 0 and branch.shape == residual.shape,
        "gated_residual_norm_modulate_ shape mismatch",
    )
    _require(
        branch.is_contiguous() and branch.storage_offset() % 4 == 0 and branch.numel() < 2**31,
        "gated_residual_norm_modulate_ needs a contiguous 4-aligned branch",
    )
    _require(residual.dtype == torch.float32, "residual must be FP32")
    res_batch_stride = _row_contiguous_3d(residual, "residual")
    _require_fp32(post_weight=post_weight, next_weight=next_weight)
    _require(
        post_weight.numel() == width and next_weight.numel() == width,
        "gated_residual_norm_modulate_ gain width mismatch",
    )
    if out is None:
        out = torch.empty(residual.shape, device=residual.device, dtype=out_dtype)
        out_batch_stride = 0 if batch == 1 else tokens * width
    else:
        _require(
            out.shape == residual.shape
            and out.dtype == out_dtype
            and out.device == residual.device
            and not _buffers_overlap(out, residual)
            and not _buffers_overlap(out, branch),
            "gated_residual_norm_modulate_ out must be a distinct buffer matching residual",
        )
        out_batch_stride = _row_contiguous_3d(out, "out")
    gate, post_mod_stride = _per_batch(gate, batch, width)
    next_shift, next_shift_stride = _per_batch(next_shift, batch, width)
    next_scale, next_scale_stride = _per_batch(next_scale, batch, width)
    if next_shift_stride != next_scale_stride:
        next_shift, next_scale = next_shift.contiguous(), next_scale.contiguous()
        next_shift_stride = width
    prefix = "gated_residual_norm_modulate_2560" if width == 2560 else "gated_residual_norm_modulate"
    name = f"{prefix}_{_TYPE_NAMES[branch.dtype]}_{_TYPE_NAMES[out_dtype]}"
    getattr(_library(), name)(
        residual,
        branch,
        post_weight,
        gate,
        next_weight,
        next_shift,
        next_scale,
        out,
        tokens,
        width,
        res_batch_stride,
        out_batch_stride,
        post_mod_stride,
        next_shift_stride,
        float(post_eps),
        float(next_eps),
        threads=[128 * tokens, batch, 1],
        group_size=[128, 1, 1],
    )
    return out


def _aligned(t: torch.Tensor) -> bool:
    """Rows the kernels can read as aligned four-element vectors."""
    return t.stride(-1) == 1 and t.storage_offset() % 4 == 0 and (t.dim() < 2 or t.stride(-2) % 4 == 0)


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
        suffix = _SHORT_TYPES[a.dtype]
        if a.numel() % 4 == 0 and a.storage_offset() % 4 == 0 and b.storage_offset() % 4 == 0:
            n_vec4 = a.numel() // 4
            n_threads = (n_vec4 + 1) // 2
            getattr(_library(), f"silu_mul4_ilp2_{suffix}")(
                a, b, n_vec4, threads=[n_threads], group_size=[min(256, n_threads)]
            )
        else:
            n = a.numel() // 2
            getattr(_library(), f"silu_mul2_{suffix}")(a, b, threads=[n], group_size=[min(256, n)])
        return a
    return F.silu(a) * b


def swiglu_up_nax(
    x: torch.Tensor,
    w1: torch.Tensor,
    w3: torch.Tensor,
    *,
    b1: torch.Tensor | None = None,
    b3: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Dual-GEMM SwiGLU ``silu(x @ w1^T) * (x @ w3^T)`` using Metal 4.0 NAX.

    Supports arbitrary leading batch/token dimensions ``[..., K]`` with ``w1, w3: [N, K]``.
    Falls back cleanly to ``silu_mul_(F.linear(x, w1, b1), F.linear(x, w3, b3))`` when
    NAX is unavailable, gradients are enabled, biases are present, or dtypes differ.
    """
    _require(x.dim() >= 2 and w1.dim() == 2 and w3.dim() == 2, "swiglu_up_nax expects 2D+ x and 2D weights")
    n_out, k_in = w1.shape
    _require(w3.shape == (n_out, k_in) and x.shape[-1] == k_in, "swiglu_up_nax shape mismatch")
    out_shape = (*x.shape[:-1], n_out)
    m_rows = x.numel() // k_in if k_in > 0 else 0

    use_nax = (
        not torch.is_grad_enabled()
        and x.device.type == "mps"
        and x.device == w1.device == w3.device
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == w1.dtype == w3.dtype
        and b1 is None
        and b3 is None
        and m_rows > 0
        and n_out > 0
        and k_in > 0
        and k_in % 32 == 0
        and x.numel() < 2**31
        and w1.numel() < 2**31
        and m_rows * n_out < 2**31
        and has_nax()
    )
    if use_nax:
        x_c = x.contiguous()
        w1_c = w1.contiguous()
        w3_c = w3.contiguous()
        if out is None:
            out_buf = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        else:
            _require(
                out.shape == out_shape
                and out.dtype == x.dtype
                and out.device == x.device
                and out.is_contiguous()
                and not _buffers_overlap(out, x_c)
                and not _buffers_overlap(out, w1_c)
                and not _buffers_overlap(out, w3_c),
                "swiglu_up_nax out must be a distinct contiguous buffer matching output shape",
            )
            out_buf = out
        suffix = _SHORT_TYPES[x.dtype]
        gx = (n_out + 63) // 64
        if m_rows <= 48:
            gy = (m_rows + 31) // 32
            kname = f"swiglu_up_nax_32x64_{suffix}"
            tg_threads = 64
        else:
            gy = (m_rows + 63) // 64
            kname = f"swiglu_up_nax_{suffix}"
            tg_threads = 128
        getattr(_library(), kname)(
            x_c,
            w1_c,
            w3_c,
            out_buf,
            m_rows,
            n_out,
            k_in,
            threads=[gx * tg_threads, gy, 1],
            group_size=[tg_threads, 1, 1],
        )
        return out_buf

    if (
        out is not None
        and not torch.is_grad_enabled()
        and m_rows > 0
        and n_out > 0
        and out.shape == out_shape
        and out.device == x.device
        and out.dtype == x.dtype
        and out.is_contiguous()
        and not any(_buffers_overlap(out, t) for t in (x, w1, w3, b1, b3) if t is not None)
    ):
        x_2d = x.reshape(m_rows, k_in)
        out_2d = out.view(m_rows, n_out)
        if b1 is None:
            torch.mm(x_2d, w1.t(), out=out_2d)
        else:
            torch.addmm(b1, x_2d, w1.t(), out=out_2d)
        res = silu_mul_(out, F.linear(x, w3, b3))
        if res is out:
            return out
    else:
        res = silu_mul_(F.linear(x, w1, b1), F.linear(x, w3, b3))
    if out is not None:
        _require(out.shape == out_shape and out.dtype == res.dtype, "swiglu_up_nax out mismatch")
        out.copy_(res)
        return out
    return res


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
        or not 0 < gate_logits.numel() < 2**31
        or attn_out.numel() >= 2**31
    ):
        return None
    d4 = head_dim // 4
    g_name = _SHORT_TYPES[gate_logits.dtype]
    a_name = _SHORT_TYPES[attn_out.dtype]
    getattr(_library(), f"gated_attn_transpose_{g_name}_{a_name}")(
        gate_logits,
        attn_out,
        n_out,
        n_attn,
        heads,
        d4,
        token_offset,
        threads=[d4, heads, batch * n_out],
        group_size=[min(32, d4), _largest_divisor_le(heads, 8), 1],
    )
    return gate_logits


def _v_strided_layout(
    v: torch.Tensor, batch: int, n_kv: int, h_kv: int, head_dim: int
) -> tuple[int, int] | None:
    """Validate token-major ``v`` (``[B, N_kv, H_kv*D]`` or ``[B, N_kv, H_kv, D]``, including
    row-strided slices like PiT ``qkv[..., 2*W:]``) for 128-bit NAX loads.

    Returns ``(v_token_stride, v_batch_stride)`` in elements, or ``None`` if a contiguous copy is needed.
    """
    if v.dim() == 4:
        if v.shape != (batch, n_kv, h_kv, head_dim):
            raise ValueError(f"v shape {tuple(v.shape)} does not match ({batch}, {n_kv}, {h_kv}, {head_dim})")
        if not v.is_contiguous() or v.storage_offset() % 8 != 0:
            return None
        tok_stride = h_kv * head_dim
        return tok_stride, 0 if batch == 1 else n_kv * tok_stride
    if v.dim() == 3:
        if v.shape != (batch, n_kv, h_kv * head_dim):
            raise ValueError(f"v shape {tuple(v.shape)} does not match ({batch}, {n_kv}, {h_kv * head_dim})")
        if v.stride(2) != 1 or v.storage_offset() % 8 != 0:
            return None
        tok_stride = h_kv * head_dim if n_kv == 1 else v.stride(1)
        batch_stride = 0 if batch == 1 else v.stride(0)
        if tok_stride % 8 != 0 or batch_stride % 8 != 0 or tok_stride < h_kv * head_dim:
            return None
        return tok_stride, batch_stride
    raise ValueError("v must be 3D [B, N_kv, H_kv*D] or 4D [B, N_kv, H_kv, D]")


def flash_attn_gqa_gated(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v: torch.Tensor,
    gate_logits: torch.Tensor | None = None,
    *,
    gate_y: torch.Tensor | None = None,
    gate_x: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    scale: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Metal 4.0 / Apple10 NAX FlashAttention directly on token-major ``[B, N, H, 128]`` tensors.

    Supports three epilogue modes with zero transpose copies:
    - **Single-stream gated** (``gate_logits`` provided): updates ``gate_logits``
      ``[B, N_q, H_q * 128]`` in place with ``attn * sigmoid(gate_logits)`` and returns it
      (including ``image_only`` where ``N_q < N_kv``).
    - **Dual-stream split gated** (``gate_y`` and ``gate_x`` provided): updates both
      ``gate_y`` ``[B, n_text, H_q * 128]`` and ``gate_x`` ``[B, n_img, H_q * 128]``
      (``n_text + n_img == N_q``) in place in one pass and returns ``(gate_y, gate_x)``.
    - **Ungated** (all gate args ``None``, e.g. PiT MHA): writes contiguous
      ``[B, N_q, H_q * 128]`` directly into ``out`` (allocated if omitted) and returns it.

    Falls back cleanly to ``F.scaled_dot_product_attention`` + ``gated_attn_transpose_``
    on CPU, non-NAX Macs, grad-enabled execution, or unsupported head/dtype shapes.
    """
    _require(q_nhd.dim() == 4 and k_nhd.dim() == 4, "q_nhd and k_nhd must be 4D [B, N, H, D]")
    batch, n_q, h_q, head_dim = q_nhd.shape
    k_batch, n_kv, h_kv, k_dim = k_nhd.shape
    _require(
        batch == k_batch and head_dim == k_dim and h_kv > 0 and h_q > 0 and h_q % h_kv == 0,
        "flash_attn_gqa_gated Q/K shape or GQA head ratio mismatch",
    )

    dual_mode = gate_y is not None or gate_x is not None
    if dual_mode:
        _require(
            gate_y is not None and gate_x is not None and gate_logits is None and out is None,
            "dual-stream mode requires both gate_y and gate_x, with gate_logits=None and out=None",
        )
        assert gate_y is not None and gate_x is not None
        _require(
            gate_y.dim() == 3
            and gate_x.dim() == 3
            and gate_y.shape[0] == batch
            and gate_x.shape[0] == batch
            and gate_y.shape[2] == h_q * head_dim
            and gate_x.shape[2] == h_q * head_dim
            and gate_y.shape[1] + gate_x.shape[1] == n_q
            and gate_y.dtype == gate_x.dtype,
            "flash_attn_gqa_gated dual gate_y/gate_x shape or dtype mismatch",
        )
        epilogue_mode = 2
        target_dtype = gate_y.dtype
        n_text = gate_y.shape[1]
    elif gate_logits is not None:
        _require(out is None, "flash_attn_gqa_gated accepts either gate_logits or out, not both")
        _require(
            gate_logits.shape == (batch, n_q, h_q * head_dim),
            "flash_attn_gqa_gated gate_logits shape mismatch",
        )
        epilogue_mode = 1
        target_dtype = gate_logits.dtype
        n_text = 0
    else:
        epilogue_mode = 0
        target_dtype = out.dtype if out is not None else (out_dtype or q_nhd.dtype)
        n_text = 0
        if out is not None:
            _require(
                out.shape == (batch, n_q, h_q * head_dim) and out.dtype == target_dtype,
                "flash_attn_gqa_gated out shape or dtype mismatch",
            )

    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    # Check NAX fast-path eligibility (Metal 4.0 / Apple10, D=128, BF16/FP16,
    # specialized Trunk GQA-4 (20, 5) or PiT MHA (10, 10)).
    v_strides = _v_strided_layout(v, batch, n_kv, h_kv, head_dim)
    is_trunk_gqa4 = (h_q, h_kv) == (20, 5)
    is_pit_mha = (h_q, h_kv) == (10, 10) and epilogue_mode in (0, 1)
    can_nax = (
        not torch.is_grad_enabled()
        and batch > 0
        and n_q > 0
        and n_kv > 0
        and math.isfinite(attn_scale)
        and attn_scale > 0.0
        and q_nhd.device.type == "mps"
        and k_nhd.device == q_nhd.device
        and v.device == q_nhd.device
        and head_dim == HEAD_DIM
        and q_nhd.dtype in (torch.bfloat16, torch.float16)
        and k_nhd.dtype == q_nhd.dtype
        and target_dtype in (torch.bfloat16, torch.float16)
        and (is_trunk_gqa4 or is_pit_mha)
        and q_nhd.is_contiguous()
        and k_nhd.is_contiguous()
        and q_nhd.storage_offset() % 8 == 0
        and k_nhd.storage_offset() % 8 == 0
        and q_nhd.numel() < 2**31
        and k_nhd.numel() < 2**31
        and has_nax()
    )
    if can_nax:
        if epilogue_mode == 1:
            assert gate_logits is not None
            can_nax = (
                gate_logits.device == q_nhd.device
                and gate_logits.is_contiguous()
                and gate_logits.storage_offset() % 4 == 0
                and gate_logits.numel() < 2**31
                and not _buffers_overlap(gate_logits, q_nhd)
                and not _buffers_overlap(gate_logits, k_nhd)
                and not _buffers_overlap(gate_logits, v)
            )
        elif epilogue_mode == 2:
            assert gate_y is not None and gate_x is not None
            can_nax = (
                gate_y.device == q_nhd.device
                and gate_x.device == q_nhd.device
                and gate_y.is_contiguous()
                and gate_x.is_contiguous()
                and gate_y.storage_offset() % 4 == 0
                and gate_x.storage_offset() % 4 == 0
                and 0 < gate_y.numel() < 2**31
                and 0 < gate_x.numel() < 2**31
                and not _buffers_overlap(gate_y, gate_x)
                and not _buffers_overlap(gate_y, q_nhd)
                and not _buffers_overlap(gate_y, k_nhd)
                and not _buffers_overlap(gate_y, v)
                and not _buffers_overlap(gate_x, q_nhd)
                and not _buffers_overlap(gate_x, k_nhd)
                and not _buffers_overlap(gate_x, v)
            )
        elif out is not None:
            can_nax = (
                out.device == q_nhd.device
                and out.is_contiguous()
                and out.storage_offset() % 4 == 0
                and out.numel() < 2**31
                and not _buffers_overlap(out, q_nhd)
                and not _buffers_overlap(out, k_nhd)
                and not _buffers_overlap(out, v)
            )

    if can_nax:
        v_in = v
        v_mult = 1
        base_v_stride = h_kv * HEAD_DIM
        if (
            is_pit_mha
            and epilogue_mode == 0
            and v_in.dtype == q_nhd.dtype
            and v_strides is not None
            and v_strides[0] == 3 * base_v_stride
            and (batch == 1 or v_strides[1] == n_kv * 3 * base_v_stride)
        ):
            v_mult = 3
        elif v_in.dtype != q_nhd.dtype or v_strides is None or v_strides[0] != base_v_stride:
            v_in = v_in.to(dtype=q_nhd.dtype).contiguous()
            v_mult = 1
        elif batch > 1 and v_strides[1] != n_kv * base_v_stride:
            v_in = v_in.contiguous()
            v_mult = 1

        if batch * n_kv * base_v_stride * v_mult < 2**31:
            if epilogue_mode == 0:
                out_a = (
                    out
                    if out is not None
                    else q_nhd.new_empty(batch, n_q, h_q * HEAD_DIM, dtype=target_dtype)
                )
                out_b = out_a
                mode_tag = "ungated"
            elif epilogue_mode == 1:
                assert gate_logits is not None
                out_a = gate_logits
                out_b = gate_logits
                mode_tag = "gated"
            else:
                assert gate_y is not None and gate_x is not None
                out_a = gate_y
                out_b = gate_x
                mode_tag = "dual"

            attn_tag = _SHORT_TYPES[q_nhd.dtype]
            out_tag = _SHORT_TYPES[target_dtype]
            if is_trunk_gqa4:
                nsimd, q_heads_tg = 16, 2
                kname = f"fa_nax_20_5_{mode_tag}_{attn_tag}_{out_tag}"
            else:
                nsimd, q_heads_tg = 16, 1
                kname = f"fa_nax_10_10_{mode_tag}_v{v_mult}_{attn_tag}_{out_tag}"
            q_tiles_tg = nsimd // q_heads_tg
            gx = (n_q + q_tiles_tg * 16 - 1) // (q_tiles_tg * 16)
            gy = h_q // q_heads_tg

            getattr(_library(), kname)(
                q_nhd,
                k_nhd,
                v_in,
                out_a,
                out_b,
                n_q,
                n_kv,
                n_text,
                float(attn_scale * _LOG2E),
                threads=[gx * nsimd * 32, gy, batch],
                group_size=[nsimd * 32, 1, 1],
            )
            if epilogue_mode == 2:
                return out_a, out_b
            return out_a

    # Clean fallback: PyTorch SDPA + gated_attn_transpose_ / contiguous merge.
    v_nhd = v.unflatten(2, (h_kv, head_dim)) if v.dim() == 3 else v
    if v_nhd.dtype != q_nhd.dtype:
        v_nhd = v_nhd.to(q_nhd.dtype)
    sdpa_out = F.scaled_dot_product_attention(
        q_nhd.transpose(1, 2),
        k_nhd.transpose(1, 2),
        v_nhd.transpose(1, 2),
        scale=attn_scale,
        enable_gqa=(h_kv != h_q),
    )
    if epilogue_mode == 1:
        assert gate_logits is not None
        fused = gated_attn_transpose_(gate_logits, sdpa_out, token_offset=0)
        if fused is not None:
            return fused
        merged = sdpa_out.transpose(1, 2).reshape(batch, n_q, h_q * head_dim).to(target_dtype)
        gate_logits.copy_(merged * torch.sigmoid(gate_logits))
        return gate_logits
    if epilogue_mode == 2:
        assert gate_y is not None and gate_x is not None
        fused_y = gated_attn_transpose_(gate_y, sdpa_out, token_offset=0)
        if fused_y is None:
            merged_y = (
                sdpa_out[:, :, :n_text]
                .transpose(1, 2)
                .reshape(batch, n_text, h_q * head_dim)
                .to(target_dtype)
            )
            gate_y.copy_(merged_y * torch.sigmoid(gate_y))
        fused_x = gated_attn_transpose_(gate_x, sdpa_out, token_offset=n_text)
        if fused_x is None:
            n_img = n_q - n_text
            merged_x = (
                sdpa_out[:, :, n_text:].transpose(1, 2).reshape(batch, n_img, h_q * head_dim).to(target_dtype)
            )
            gate_x.copy_(merged_x * torch.sigmoid(gate_x))
        return gate_y, gate_x
    if out is not None and out.is_contiguous():
        out.view(batch, n_q, h_q, head_dim).copy_(sdpa_out.transpose(1, 2))
        return out
    merged = sdpa_out.transpose(1, 2).contiguous().reshape(batch, n_q, h_q * head_dim).to(target_dtype)
    if out is not None:
        out.copy_(merged)
        return out
    return merged


flash_attn_gqa_gated_ = flash_attn_gqa_gated


# ============================================================================
# Qwen3-VL Fused Metal Kernels
# ============================================================================
def _qwen_rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _swap_halves(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((second, first), dim=-1)


def qwen_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Qwen3-VL RMSNorm matching ``text.py:42-44``:
    ``weight * (x32 * rsqrt(mean(x32^2) + eps)).to(x.dtype)`` for arbitrary widths.
    """
    _require(x.dim() >= 1, "qwen_rms_norm expects at least 1D input")
    width = x.shape[-1]
    _require(weight.numel() == width, "qwen_rms_norm weight width mismatch")
    if out is not None:
        _require(
            out.shape == x.shape and out.dtype == x.dtype and out.device == x.device,
            "qwen_rms_norm out shape/dtype/device mismatch",
        )
    if (
        torch.is_grad_enabled()
        or x.device.type != "mps"
        or weight.device != x.device
        or x.dtype not in _TYPE_NAMES
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.numel() == 0
        or x.numel() >= 2**31
        or (
            out is not None
            and (not out.is_contiguous() or _buffers_overlap(out, x) or _buffers_overlap(out, weight))
        )
    ):
        res = _qwen_rms_norm_ref(x, weight, eps)
        if out is not None:
            out.copy_(res)
            return out
        return res
    out_buf = torch.empty_like(x) if out is None else out
    rows = x.numel() // width
    tname = _TYPE_NAMES[x.dtype]
    if (
        width == 2560
        and x.storage_offset() % 4 == 0
        and out_buf.storage_offset() % 4 == 0
        and weight.storage_offset() % 4 == 0
    ):
        getattr(_library(), f"qwen_rms_norm_2560_{tname}")(
            x, weight, out_buf, width, float(eps), threads=[128 * rows], group_size=[128]
        )
    elif (
        width == 128
        and x.storage_offset() % 2 == 0
        and out_buf.storage_offset() % 2 == 0
        and weight.storage_offset() % 2 == 0
    ):
        getattr(_library(), f"qwen_rms_norm_128_{tname}")(
            x, weight, out_buf, width, float(eps), threads=[32 * rows], group_size=[32]
        )
    else:
        getattr(_library(), f"qwen_rms_norm_gen_{tname}")(
            x, weight, out_buf, width, float(eps), threads=[128 * rows], group_size=[128]
        )
    return out_buf


def qwen_residual_rms_norm_(
    h: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``h = h + branch`` (in ``h.dtype``) fused with ``qwen_rms_norm(h, weight, eps)``."""
    _require(h.shape == branch.shape and h.dim() >= 1, "qwen_residual_rms_norm_ shape mismatch")
    width = h.shape[-1]
    _require(weight.numel() == width, "qwen_residual_rms_norm_ weight width mismatch")
    if out is not None:
        _require(
            out.shape == h.shape and out.dtype == h.dtype and out.device == h.device,
            "qwen_residual_rms_norm_ out shape/dtype/device mismatch",
        )
    if (
        torch.is_grad_enabled()
        or h.device.type != "mps"
        or branch.device != h.device
        or weight.device != h.device
        or h.dtype not in _TYPE_NAMES
        or branch.dtype != h.dtype
        or weight.dtype != h.dtype
        or not h.is_contiguous()
        or not branch.is_contiguous()
        or not weight.is_contiguous()
        or h.numel() == 0
        or h.numel() >= 2**31
        or (
            out is not None
            and (
                not out.is_contiguous()
                or _buffers_overlap(out, h)
                or _buffers_overlap(out, branch)
                or _buffers_overlap(out, weight)
            )
        )
    ):
        h.add_(branch)
        res = _qwen_rms_norm_ref(h, weight, eps)
        if out is not None:
            out.copy_(res)
            return out
        return res
    out_buf = torch.empty_like(h) if out is None else out
    rows = h.numel() // width
    tname = _TYPE_NAMES[h.dtype]
    if (
        width == 2560
        and h.storage_offset() % 4 == 0
        and branch.storage_offset() % 4 == 0
        and out_buf.storage_offset() % 4 == 0
        and weight.storage_offset() % 4 == 0
    ):
        getattr(_library(), f"qwen_residual_rms_norm_2560_{tname}")(
            h, branch, weight, out_buf, width, float(eps), threads=[128 * rows], group_size=[128]
        )
    else:
        getattr(_library(), f"qwen_residual_rms_norm_gen_{tname}")(
            h, branch, weight, out_buf, width, float(eps), threads=[128 * rows], group_size=[128]
        )
    return out_buf


def qwen_qk_norm_rope_(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused Q+K RMSNorm + Neox split-half RoPE matching ``text.py:243-246``.

    ``q``: ``[B, N, H_q, D]``; ``k``: ``[B, N, H_kv, D]``; ``cos``/``sin``: ``[N, D]``
    (or broadcastable leading singleton dimensions) in ``q.dtype``.
    """
    _require(q.dim() == 4 and k.dim() == 4, "qwen_qk_norm_rope_ expects 4D [B, N, H, D] tensors")
    batch, tokens, q_heads, head_dim = q.shape
    k_batch, k_tokens, k_heads, k_dim = k.shape
    _require(
        batch == k_batch and tokens == k_tokens and head_dim == k_dim and head_dim > 0 and head_dim % 2 == 0,
        "qwen_qk_norm_rope_ Q/K shape mismatch or odd head_dim",
    )
    _require(
        q_weight.numel() == head_dim and k_weight.numel() == head_dim,
        "qwen_qk_norm_rope_ gain width mismatch",
    )
    cos_2d = cos.reshape(-1, head_dim)
    sin_2d = sin.reshape(-1, head_dim)
    _require(
        cos_2d.shape == (tokens, head_dim) and sin_2d.shape == (tokens, head_dim),
        "qwen_qk_norm_rope_ cos/sin must cover [N, D]",
    )
    if (
        torch.is_grad_enabled()
        or q.device.type != "mps"
        or k.device != q.device
        or q_weight.device != q.device
        or k_weight.device != q.device
        or cos_2d.device != q.device
        or sin_2d.device != q.device
        or q.dtype not in _TYPE_NAMES
        or k.dtype != q.dtype
        or q_weight.dtype != q.dtype
        or k_weight.dtype != q.dtype
        or cos_2d.dtype != q.dtype
        or sin_2d.dtype != q.dtype
        or not q.is_contiguous()
        or not k.is_contiguous()
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or not cos_2d.is_contiguous()
        or not sin_2d.is_contiguous()
        or q.numel() == 0
        or q.numel() >= 2**31
        or k.numel() >= 2**31
        or _buffers_overlap(q, k)
    ):
        c = cos_2d[None, :, None, :]
        s = sin_2d[None, :, None, :]
        qn = _qwen_rms_norm_ref(q, q_weight, eps)
        kn = _qwen_rms_norm_ref(k, k_weight, eps)
        q.copy_(qn * c + _swap_halves(qn) * s)
        k.copy_(kn * c + _swap_halves(kn) * s)
        return q, k

    tname = _TYPE_NAMES[q.dtype]
    total_heads = q_heads + k_heads
    tg_y = _largest_divisor_le(total_heads, 8)
    if (
        head_dim == HEAD_DIM
        and q.storage_offset() % 2 == 0
        and k.storage_offset() % 2 == 0
        and q_weight.storage_offset() % 2 == 0
        and k_weight.storage_offset() % 2 == 0
        and cos_2d.storage_offset() % 2 == 0
        and sin_2d.storage_offset() % 2 == 0
    ):
        getattr(_library(), f"qwen_qk_norm_rope_128_{tname}")(
            q,
            k,
            q_weight,
            k_weight,
            cos_2d,
            sin_2d,
            batch,
            tokens,
            q_heads,
            k_heads,
            float(eps),
            threads=[32, total_heads, batch * tokens],
            group_size=[32, tg_y, 1],
        )
    else:
        getattr(_library(), f"qwen_qk_norm_rope_gen_{tname}")(
            q,
            k,
            q_weight,
            k_weight,
            cos_2d,
            sin_2d,
            batch,
            tokens,
            q_heads,
            k_heads,
            head_dim,
            float(eps),
            threads=[32, total_heads, batch * tokens],
            group_size=[32, tg_y, 1],
        )
    return q, k


PIXEL_WIDTH, PIXEL_HIDDEN = 16, 64


def _pixel_pos_1d(
    length: int, device: torch.device | str, embedder: torch.nn.Module | None = None
) -> torch.Tensor:
    """Separable 1D sincos table ``[length, 8]`` BF16 matching ``sincos_pos_embed_2d(16, H, W)``.

    Cached on ``embedder`` rather than at module scope so unloading the model frees all MPS buffers.
    """
    store: dict[tuple[int, str], torch.Tensor] | None = None
    if embedder is not None:
        store = getattr(embedder, "_pos_1d_cache", None)
        if store is None:
            store = {}
            embedder._pos_1d_cache = store
        key = (length, str(device))
        cached = store.get(key)
        if cached is not None:
            store[key] = store.pop(key)
            return cached
        while len(store) >= 8:
            del store[next(iter(store))]
    half = PIXEL_WIDTH // 4  # 4 sin + 4 cos = 8 channels per axis
    omega = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float64) / float(half)))
    pos = torch.arange(length, dtype=torch.float32).double()
    angles = torch.outer(pos, omega)
    table = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1).float()
    res = table.to(device=torch.device(device), dtype=torch.bfloat16).contiguous()
    if store is not None:
        store[(length, str(device))] = res
    return res


def pixel_rms_norm(pixels: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm(pixels) * weight`` over the last dimension, in the pixel dtype."""
    return F.rms_norm(pixels.float(), pixels.shape[-1:], weight, eps).to(pixels.dtype)


def pixel_embed_norm(
    x: torch.Tensor,
    embedder: torch.nn.Module,
    norm_weight: torch.Tensor,
    eps: float,
    pixel_dtype: torch.dtype,
    *,
    pixels_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``pixels = embedder(x.to(pixel_dtype))`` and ``h = pixel_rms_norm(pixels, norm_weight, eps)``."""
    batch, channels, height, width = x.shape
    patch = embedder.patch_size
    h_patches, w_patches = height // patch, width // patch
    shape = (batch * h_patches * w_patches, patch * patch, PIXEL_WIDTH)
    if (
        x.device.type != "mps"
        or pixel_dtype != torch.bfloat16
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or channels not in (3, 4)
        or embedder.proj.out_features != PIXEL_WIDTH
        or embedder.proj.weight.dtype != torch.bfloat16
        or embedder.proj.bias is None
        or embedder.proj.bias.dtype != torch.bfloat16
        or not embedder.proj.weight.is_contiguous()
        or not embedder.proj.bias.is_contiguous()
    ):
        pixels = embedder(x.to(pixel_dtype))
        normed = pixel_rms_norm(pixels, norm_weight, eps)
        if pixels_out is not None:
            _require(
                pixels_out.shape == pixels.shape and pixels_out.dtype == pixels.dtype,
                "pixel_embed_norm pixels_out mismatch",
            )
            pixels_out.copy_(pixels)
            pixels = pixels_out
        if normed_out is not None:
            _require(
                normed_out.shape == normed.shape and normed_out.dtype == normed.dtype,
                "pixel_embed_norm normed_out mismatch",
            )
            normed_out.copy_(normed)
            normed = normed_out
        return pixels, normed
    _require(
        0 < x.numel() < 2**31 and batch * height * width * PIXEL_WIDTH < 2**31,
        "pixel_embed_norm needs nonempty tensors with 32-bit element indexing",
    )
    _require_fp32(norm_weight=norm_weight)
    _require(norm_weight.numel() == PIXEL_WIDTH, "pixel_embed_norm gain width mismatch")
    if pixels_out is not None:
        _require(
            pixels_out.shape == shape
            and pixels_out.dtype == torch.bfloat16
            and pixels_out.device == x.device
            and pixels_out.is_contiguous()
            and pixels_out.storage_offset() % 4 == 0
            and not _buffers_overlap(pixels_out, x),
            "pixel_embed_norm pixels_out must be a distinct contiguous BF16 buffer",
        )
        pixels = pixels_out
    else:
        pixels = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
    if normed_out is not None:
        _require(
            normed_out.shape == shape
            and normed_out.dtype == torch.bfloat16
            and normed_out.device == x.device
            and normed_out.is_contiguous()
            and normed_out.storage_offset() % 4 == 0
            and not _buffers_overlap(normed_out, x)
            and not _buffers_overlap(normed_out, pixels),
            "pixel_embed_norm normed_out must be a distinct contiguous BF16 buffer",
        )
        normed = normed_out
    else:
        normed = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
    has_pos = 1 if embedder.abs_pos_embed else 0
    if has_pos:
        pos_w = _pixel_pos_1d(width, x.device, embedder)
        pos_h = _pixel_pos_1d(height, x.device, embedder)
    else:
        pos_w = pos_h = torch.empty(4, device=x.device, dtype=torch.bfloat16)
    total = batch * height * width
    grid = ((total + 255) // 256) * 256
    _library().pixel_embed_norm(
        x,
        embedder.proj.weight,
        embedder.proj.bias,
        pos_w,
        pos_h,
        norm_weight,
        pixels,
        normed,
        batch,
        channels,
        height,
        width,
        patch,
        has_pos,
        float(eps),
        threads=grid,
        group_size=256,
    )
    return pixels, normed


def pixel_mlp_reference(
    pixels: torch.Tensor,
    branch: torch.Tensor,
    mods: torch.Tensor,
    norm_weight: torch.Tensor,
    fc1: torch.nn.Linear,
    fc2: torch.nn.Linear,
    next_norm_weight: torch.Tensor,
    eps: float,
    *,
    next_eps: float | None = None,
) -> torch.Tensor:
    """The upstream post-modulated PiT update after attention; values the autocast
    path materializes are rounded to the pixel dtype."""
    dtype = pixels.dtype
    scale1, shift1, scale2, shift2 = mods.float().chunk(4, dim=-1)
    modulated = (branch.float() * (1 + scale1) + shift1).to(dtype)
    x = (pixels.float() + modulated.float()).to(dtype)
    h = F.rms_norm(x.float(), x.shape[-1:], norm_weight, eps).to(dtype)
    a = F.linear(h.float(), fc1.weight.float(), fc1.bias.float()).to(dtype)
    g = F.gelu(a.float()).to(dtype)
    mlp = F.linear(g.float(), fc2.weight.float(), fc2.bias.float()).to(dtype)
    modulated = (mlp.float() * (1 + scale2) + shift2).to(dtype)
    pixels.copy_((x.float() + modulated.float()).to(dtype))
    return F.rms_norm(
        pixels.float(), pixels.shape[-1:], next_norm_weight, eps if next_eps is None else next_eps
    ).to(dtype)


def pixel_mlp_(
    pixels: torch.Tensor,
    branch: torch.Tensor,
    mods: torch.Tensor,
    norm_weight: torch.Tensor,
    fc1: torch.nn.Linear,
    fc2: torch.nn.Linear,
    next_norm_weight: torch.Tensor,
    eps: float,
    *,
    next_eps: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finish a post-modulated PiT block in place; return the next block's normed input.

    ``pixels``/``branch``: BF16 ``[..., 16]`` (stream, attention branch);
    ``branch`` may also have half as many leading rows as ``pixels`` when CFG batch 2
    shares an identical first-block attention output.
    ``mods``: BF16 ``[..., 64]`` per pixel (scale1, shift1, scale2, shift2).
    When ``out`` is given, writes the next block's normed input into it (accepting
    non-overlapping slices of a shared workspace storage slab while rejecting overlaps).
    """
    if out is not None and _buffers_overlap(out, mods):
        raise ValueError("pixel_mlp_ out and mods must not overlap")
    eff_next_eps = eps if next_eps is None else next_eps
    shared_branch = (
        branch.shape[1:] == pixels.shape[1:]
        and pixels.shape[0] % 2 == 0
        and branch.shape[0] == pixels.shape[0] // 2
    )
    if pixels.device.type != "mps" or pixels.dtype != torch.bfloat16:
        b_full = branch.repeat(2, *([1] * (branch.dim() - 1))) if shared_branch else branch
        res = pixel_mlp_reference(
            pixels, b_full, mods, norm_weight, fc1, fc2, next_norm_weight, eps, next_eps=eff_next_eps
        )
        if out is not None:
            _require(out.shape == pixels.shape and out.dtype == pixels.dtype, "pixel_mlp_ out mismatch")
            out.copy_(res)
            return out
        return res
    _require(
        pixels.shape[-1] == PIXEL_WIDTH
        and (branch.shape == pixels.shape or shared_branch)
        and mods.shape == (*pixels.shape[:-1], 4 * PIXEL_WIDTH)
        and fc1.weight.shape == (PIXEL_HIDDEN, PIXEL_WIDTH)
        and fc2.weight.shape == (PIXEL_WIDTH, PIXEL_HIDDEN)
        and fc1.bias is not None
        and fc1.bias.shape == (PIXEL_HIDDEN,)
        and fc2.bias is not None
        and fc2.bias.shape == (PIXEL_WIDTH,),
        "pixel_mlp_ needs the released pixel-stage widths",
    )
    _require(0 < mods.numel() < 2**31, "pixel_mlp_ needs nonempty tensors with 32-bit element indexing")
    tensors = (pixels, branch, mods, fc1.weight, fc1.bias, fc2.weight, fc2.bias)
    _require(
        all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.storage_offset() % 4 == 0 for t in tensors),
        "pixel_mlp_ needs contiguous 4-aligned BF16 activations and MLP parameters",
    )
    _require_fp32(norm_weight=norm_weight, next_norm_weight=next_norm_weight)
    _require(
        norm_weight.numel() == next_norm_weight.numel() == PIXEL_WIDTH,
        "pixel_mlp_ gain width mismatch",
    )
    if out is not None:
        _require(
            out.shape == pixels.shape
            and out.dtype == torch.bfloat16
            and out.device == pixels.device
            and out.is_contiguous()
            and out.storage_offset() % 4 == 0
            and not _buffers_overlap(out, pixels)
            and not _buffers_overlap(out, branch),
            "pixel_mlp_ out must be a distinct contiguous BF16 buffer matching pixels",
        )
        next_input = out
    else:
        next_input = torch.empty_like(pixels)
    n_pixels = pixels.numel() // PIXEL_WIDTH
    branch_pixels = branch.numel() // PIXEL_WIDTH
    grid = ((n_pixels + 255) // 256) * 256
    _library().pixel_mlp(
        pixels,
        branch,
        mods,
        norm_weight,
        fc1.weight,
        fc1.bias,
        fc2.weight,
        fc2.bias,
        next_norm_weight,
        next_input,
        n_pixels,
        branch_pixels,
        float(eps),
        float(eff_next_eps),
        threads=grid,
        group_size=256,
    )
    return next_input


def pixel_mlp_final(
    pixels: torch.Tensor,
    branch: torch.Tensor,
    mods: torch.Tensor,
    norm_weight: torch.Tensor,
    fc1: torch.nn.Linear,
    fc2: torch.nn.Linear,
    final_norm_weight: torch.Tensor,
    head_linear: torch.nn.Linear,
    eps: float,
    final_eps: float,
    *,
    batch: int,
    grid: tuple[int, int],
    patch: int,
    out: torch.Tensor | None = None,
    patch_offset: int = 0,
) -> torch.Tensor:
    """Final post-modulated PiT block + ``final_layer.norm`` + ``final_layer.linear``
    + unpatchify directly into a contiguous FP32 ``[B, out_channels, H, W]`` image.

    Does not write updated ``pixels`` back to DRAM because the pixel stream is dead
    after the final block. Optional ``out`` and ``patch_offset`` enable tiled PiT
    execution writing partial patch ranges directly into the final image buffer.
    """
    out_channels = head_linear.out_features
    height, width = grid[0] * patch, grid[1] * patch
    p2 = patch * patch
    total_patches = batch * grid[0] * grid[1]
    _require(patch_offset >= 0, "pixel_mlp_final patch_offset must be nonnegative")
    _require(
        pixels.numel() > 0 and pixels.numel() % (p2 * PIXEL_WIDTH) == 0,
        "pixel_mlp_final pixels must contain a positive whole number of patches",
    )
    tile_patches = pixels.numel() // (p2 * PIXEL_WIDTH)
    _require(
        patch_offset + tile_patches <= total_patches,
        "pixel_mlp_final patch_offset + tile_patches exceeds image patch count",
    )
    if out is None:
        _require(
            patch_offset == 0 and tile_patches == total_patches,
            "pixel_mlp_final requires an explicit out buffer when writing a partial patch range",
        )
    else:
        _require(
            out.shape == (batch, out_channels, height, width)
            and out.dtype == torch.float32
            and out.device == pixels.device
            and out.is_contiguous()
            and not _buffers_overlap(out, pixels)
            and not _buffers_overlap(out, branch)
            and not _buffers_overlap(out, mods),
            "pixel_mlp_final out must be a distinct contiguous FP32 [B, C, H, W] buffer",
        )

    shared_branch = (
        branch.shape[1:] == pixels.shape[1:]
        and pixels.shape[0] % 2 == 0
        and branch.shape[0] == pixels.shape[0] // 2
    )
    if (
        pixels.device.type != "mps"
        or pixels.dtype != torch.bfloat16
        or out_channels not in (3, 4)
        or head_linear.weight.dtype != torch.bfloat16
        or (head_linear.bias is not None and head_linear.bias.dtype != torch.bfloat16)
    ):
        b_full = branch.repeat(2, *([1] * (branch.dim() - 1))) if shared_branch else branch
        h = pixel_mlp_reference(
            pixels.clone(), b_full, mods, norm_weight, fc1, fc2, final_norm_weight, eps, next_eps=final_eps
        )
        tile_out = F.linear(h.to(head_linear.weight.dtype), head_linear.weight, head_linear.bias).float()
        if patch_offset == 0 and tile_patches == total_patches:
            full = (
                tile_out.reshape(batch, grid[0], grid[1], patch, patch, out_channels)
                .permute(0, 5, 1, 3, 2, 4)
                .contiguous()
                .reshape(batch, out_channels, height, width)
            )
            if out is not None:
                out.copy_(full)
                return out
            return full
        assert out is not None
        tile_patches_img = tile_out.reshape(tile_patches, patch, patch, out_channels).permute(0, 3, 1, 2)
        patches_per_img = grid[0] * grid[1]
        for idx_p in range(tile_patches):
            gp = patch_offset + idx_p
            b_i = gp // patches_per_img
            rem_p = gp - b_i * patches_per_img
            py, px = divmod(rem_p, grid[1])
            out[b_i, :, py * patch : (py + 1) * patch, px * patch : (px + 1) * patch] = tile_patches_img[
                idx_p
            ]
        return out

    _require(
        pixels.shape[-1] == PIXEL_WIDTH
        and (branch.shape == pixels.shape or shared_branch)
        and mods.shape == (*pixels.shape[:-1], 4 * PIXEL_WIDTH)
        and fc1.weight.shape == (PIXEL_HIDDEN, PIXEL_WIDTH)
        and fc2.weight.shape == (PIXEL_WIDTH, PIXEL_HIDDEN)
        and fc1.bias is not None
        and fc1.bias.shape == (PIXEL_HIDDEN,)
        and fc2.bias is not None
        and fc2.bias.shape == (PIXEL_WIDTH,)
        and head_linear.weight.shape == (out_channels, PIXEL_WIDTH)
        and (head_linear.bias is None or head_linear.bias.shape == (out_channels,)),
        "pixel_mlp_final needs the released pixel-stage widths",
    )
    tensors = [pixels, branch, mods, fc1.weight, fc1.bias, fc2.weight, fc2.bias, head_linear.weight]
    if head_linear.bias is not None:
        tensors.append(head_linear.bias)
    _require(
        all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.storage_offset() % 4 == 0 for t in tensors),
        "pixel_mlp_final needs contiguous 4-aligned BF16 activations and MLP/head parameters",
    )
    _require_fp32(norm_weight=norm_weight, final_norm_weight=final_norm_weight)
    _require(
        norm_weight.numel() == final_norm_weight.numel() == PIXEL_WIDTH,
        "pixel_mlp_final gain width mismatch",
    )
    n_pixels = pixels.numel() // PIXEL_WIDTH
    branch_pixels = branch.numel() // PIXEL_WIDTH
    _require(
        n_pixels < 2**28 and batch * out_channels * height * width < 2**31,
        "pixel_mlp_final exceeds 32-bit element indexing",
    )
    out_image = (
        out
        if out is not None
        else torch.empty((batch, out_channels, height, width), device=pixels.device, dtype=torch.float32)
    )
    has_head_bias = 1 if head_linear.bias is not None else 0
    head_bias = head_linear.bias if head_linear.bias is not None else head_linear.weight
    launch_grid = ((n_pixels + 255) // 256) * 256
    _library().pixel_mlp_final(
        pixels,
        branch,
        mods,
        norm_weight,
        fc1.weight,
        fc1.bias,
        fc2.weight,
        fc2.bias,
        final_norm_weight,
        head_linear.weight,
        head_bias,
        out_image,
        n_pixels,
        branch_pixels,
        height,
        width,
        patch,
        out_channels,
        has_head_bias,
        float(eps),
        float(final_eps),
        patch_offset,
        threads=launch_grid,
        group_size=256,
    )
    return out_image
