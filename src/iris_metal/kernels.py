"""Fused Metal kernels for the transformer trunk, with PyTorch references.

- ``qk_norm_rope_nhd``: per-head RMSNorm + RoPE -> token-major ``[B, N, H, D]``
  (in place when eligible) for one query or key projection.
- ``rms_norm_modulate``: single-pass register-cached RMSNorm + adaLN modulation
  + downcast, supporting strided batch slices.
- ``gated_residual_rms_norm_``: single-pass register-cached sandwich post-norm +
  adaLN gate + residual add, in place on the FP32 residual stream (including
  strided batch slices).
- ``gated_residual_norm_modulate_``: bitwise-exact fusion of
  ``gated_residual_rms_norm_`` and the next branch's ``rms_norm_modulate``,
  reusing the updated FP32 residual in registers without a DRAM round-trip.
- ``pixel_embed_norm``: fused ``PixelEmbedder`` (projection + separable 1D
  sincos pos + patchify) and first ``pixel_rms_norm`` in one pass.
- ``pixel_mlp_``: the per-pixel half of a pixel-transformer block (both
  modulated residual adds, RMSNorm and the 16 -> 64 -> 16 GELU MLP with
  threadgroup-cached weights) plus the RMSNorm that feeds the next block, one
  thread per pixel.
- ``pixel_mlp_final``: final pixel-transformer block fusing ``pixel_mlp_``
  (skipping the dead ``pixels`` write), ``final_layer.norm``,
  ``final_layer.linear``, unpatchify and FP32 image scatter-write in one pass.
- ``silu_mul_``: exact in-place SwiGLU ``a = silu(a) * b`` for BF16/FP16.
- ``gated_attn_transpose_``: exact in-place ``[B, H, N, D] -> [B, N, H*D]``
  attention output transpose + sigmoid content gate multiply.

Rounding is deliberately coarser-grained than the upstream autocast path,
which rounds after nearly every elementwise op: norms, gains, modulation and
rotation are computed in FP32 and rounded once on store. That is closer to an
FP32 forward, not bit-identical to the reference. Queries and keys are bounded
by their RMSNorm, so they may be stored in FP16, which holds them with 8x the
precision of BF16.

The ``float*`` kernel arguments (norm gains, rotary tables, modulation) must
be FP32; the wrappers check this, since a BF16 gain would be misread silently.
"""

from functools import cache

import torch

HEAD_DIM = 128

_SOURCE = r"""
#include <c10/metal/special_math.h>
#include <metal_stdlib>
using namespace metal;

// Interleaved float2 (cos, sin) table, writing token-major [B, N_dst, H, 128]
// (which can alias src for zero-allocation in-place single-stream Q/K).
// Grid: (32, heads, batch * n_src) -> contiguous reads and contiguous writes.
template <typename T, typename U>
kernel void qk_norm_rope_nhd(
    device const T* src [[buffer(0)]],
    device U* dst [[buffer(1)]],
    device const float2* w2 [[buffer(2)]],
    device const float2* cis [[buffer(3)]],
    constant uint& n_src [[buffer(4)]],
    constant uint& n_dst [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& dst_offset [[buffer(7)]],
    constant uint& cis_offset [[buffer(8)]],
    constant uint& row_stride [[buffer(9)]],
    constant uint& col_offset [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint lane = pos.x;
  const uint head = pos.y;
  if (head >= heads) {
    return;
  }
  const uint bt = pos.z;
  const uint batch = bt / n_src;
  const uint token = bt - batch * n_src;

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

#define INSTANTIATE_QK(T, U)                                                               \
  template [[host_name("qk_norm_rope_nhd_" #T "_" #U)]] kernel void qk_norm_rope_nhd<T, U>( \
      device const T*, device U*, device const float2*, device const float2*,              \
      constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,      \
      constant uint&, constant uint&, constant float&, uint3);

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

// Single-pass 4-SIMD (128-thread) row kernels for width <= 4096 (e.g. D=2560:
// 5 float4s per thread = 20 registers), so each input row is read from DRAM
// exactly once instead of twice. Larger widths fall back to the 2-pass loop.
constant constexpr uint ROW_TG = 128;
constant constexpr uint MAX_REG_VECS = 8;

template <typename T, typename U>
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
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint token = tg_pos.x;
  const uint batch = tg_pos.y;
  const uint row = batch * tokens + token;
  const uint width4 = width >> 2;
  device const vec<T, 4>* x4 = reinterpret_cast<device const vec<T, 4>*>(
      x + batch * x_batch_stride + token * width);
  device vec<U, 4>* o4 = reinterpret_cast<device vec<U, 4>*>(out + row * width);
  device const float4* w4 = reinterpret_cast<device const float4*>(weight);
  device const float4* sh4 = reinterpret_cast<device const float4*>(shift + batch * mod_stride);
  device const float4* sc4 = reinterpret_cast<device const float4*>(scale + batch * mod_stride);

  threadgroup float sh_ss[4];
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

template <typename T>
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
  const uint width4 = width >> 2;
  device const vec<T, 4>* b4 = reinterpret_cast<device const vec<T, 4>*>(branch + row * width);
  device float4* x4 = reinterpret_cast<device float4*>(
      residual + batch * res_batch_stride + token * width);
  device const float4* w4 = reinterpret_cast<device const float4*>(weight);
  device const float4* g4 = reinterpret_cast<device const float4*>(gate + batch * mod_stride);

  threadgroup float sh_ss[4];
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

template <typename T, typename U>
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

  threadgroup float sh_ss1[4], sh_ss2[4];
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

#define INSTANTIATE_ROW(T, U)                                                                  \
  template [[host_name("rms_norm_modulate_" #T "_" #U)]] kernel void rms_norm_modulate<T, U>(   \
      device const T*, device U*, device const float*, device const float*,                    \
      device const float*, constant uint&, constant uint&, constant float&, constant uint&,    \
      constant uint&, uint, uint, uint, uint3);

INSTANTIATE_ROW(float, bfloat);
INSTANTIATE_ROW(float, float);
INSTANTIATE_ROW(float, half);

#define INSTANTIATE_RESIDUAL(T)                                                                 \
  template [[host_name("gated_residual_rms_norm_" #T)]] kernel void gated_residual_rms_norm<T>( \
      device float*, device const T*, device const float*, device const float*,                 \
      constant uint&, constant uint&, constant float&, constant uint&, constant uint&,          \
      uint, uint, uint, uint3);

INSTANTIATE_RESIDUAL(bfloat);
INSTANTIATE_RESIDUAL(float);
INSTANTIATE_RESIDUAL(half);

#define INSTANTIATE_RESIDUAL_MOD(T, U)                                                                     \
  template [[host_name("gated_residual_norm_modulate_" #T "_" #U)]] kernel void                            \
  gated_residual_norm_modulate<T, U>(                                                                      \
      device float*, device const T*, device const float*, device const float*, device const float*,       \
      device const float*, device const float*, device U*, constant uint&, constant uint&, constant uint&, \
      constant uint&, constant uint&, constant uint&, constant float&, constant float&,                    \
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

inline float fast_exact_gelu_bf16(float a) {
  if (a >= 5.0f) return a;
  if (a <= -10.0f && isfinite(a)) return -0.0f;
  return round_bf16(0.5f * a * (1.0f + c10::metal::erf(a * M_SQRT1_2_F)));
}

inline void store_normed4(
    device bfloat4* out4, thread const float4* x4, threadgroup const float4* w4, float eps) {
  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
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

  // Cooperative load by 256-thread threadgroup (256 threads == 64 * 4!)
  if (tid < PIX_HIDDEN * PIX4) {
    const uint j = tid >> 2;
    const uint g = tid & 3;
    const uint base = j * PIX + g * 4;
    tg_fc1_w[tid] = float4(
        float(fc1_weight[base]),
        float(fc1_weight[base + 1]),
        float(fc1_weight[base + 2]),
        float(fc1_weight[base + 3]));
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
    const uint c0 = tid * 4;
    tg_fc2_b[tid] = float4(
        float(fc2_bias[c0]), float(fc2_bias[c0 + 1]), float(fc2_bias[c0 + 2]), float(fc2_bias[c0 + 3]));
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
  for (int g = 0; g < PIX4; ++g) {
    const float4 attn = float4(br[g]);
    const float4 modulated = round_bf16_4(attn * (1.0f + float4(mod[g])) + float4(mod[PIX4 + g]));
    x4[g] = round_bf16_4(float4(pix[g]) + modulated);
  }

  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
  float4 h4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    h4[g] = round_bf16_4(x4[g] * r * tg_norm_w[g]);
  }

  float4 out4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    out4[g] = tg_fc2_b[g];
  }
  for (int j = 0; j < PIX_HIDDEN; ++j) {
    const int base = j * PIX4;
    const float a = round_bf16(
        tg_fc1_b[j]
        + dot(h4[0], tg_fc1_w[base])
        + dot(h4[1], tg_fc1_w[base + 1])
        + dot(h4[2], tg_fc1_w[base + 2])
        + dot(h4[3], tg_fc1_w[base + 3]));
    const float g_val = fast_exact_gelu_bf16(a);
    out4[0] += g_val * tg_fc2_wT[base];
    out4[1] += g_val * tg_fc2_wT[base + 1];
    out4[2] += g_val * tg_fc2_wT[base + 2];
    out4[3] += g_val * tg_fc2_wT[base + 3];
  }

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
    const uint base = j * PIX + g * 4;
    tg_fc1_w[tid] = float4(
        float(fc1_weight[base]),
        float(fc1_weight[base + 1]),
        float(fc1_weight[base + 2]),
        float(fc1_weight[base + 3]));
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
    const uint c0 = tid * 4;
    tg_fc2_b[tid] = float4(
        float(fc2_bias[c0]), float(fc2_bias[c0 + 1]), float(fc2_bias[c0 + 2]), float(fc2_bias[c0 + 3]));
    tg_norm_w[tid] = norm_weight[tid];
    tg_final_w[tid] = final_norm_weight[tid];
  }
  if (tid < out_channels * PIX4) {
    const uint oc = tid >> 2;
    const uint g = tid & 3;
    const uint base = oc * PIX + g * 4;
    tg_head_w[tid] = float4(
        float(head_weight[base]),
        float(head_weight[base + 1]),
        float(head_weight[base + 2]),
        float(head_weight[base + 3]));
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
  for (int g = 0; g < PIX4; ++g) {
    const float4 attn = float4(br[g]);
    const float4 modulated = round_bf16_4(attn * (1.0f + float4(mod[g])) + float4(mod[PIX4 + g]));
    x4[g] = round_bf16_4(float4(pix[g]) + modulated);
  }

  const float ss = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r = rsqrt(ss * (1.0f / float(PIX)) + eps);
  float4 h4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    h4[g] = round_bf16_4(x4[g] * r * tg_norm_w[g]);
  }

  float4 out4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    out4[g] = tg_fc2_b[g];
  }
  for (int j = 0; j < PIX_HIDDEN; ++j) {
    const int base = j * PIX4;
    const float a = round_bf16(
        tg_fc1_b[j]
        + dot(h4[0], tg_fc1_w[base])
        + dot(h4[1], tg_fc1_w[base + 1])
        + dot(h4[2], tg_fc1_w[base + 2])
        + dot(h4[3], tg_fc1_w[base + 3]));
    const float g_val = fast_exact_gelu_bf16(a);
    out4[0] += g_val * tg_fc2_wT[base];
    out4[1] += g_val * tg_fc2_wT[base + 1];
    out4[2] += g_val * tg_fc2_wT[base + 2];
    out4[3] += g_val * tg_fc2_wT[base + 3];
  }

  for (int g = 0; g < PIX4; ++g) {
    const float4 mlp = round_bf16_4(out4[g]);
    const float4 modulated = round_bf16_4(mlp * (1.0f + float4(mod[2 * PIX4 + g])) + float4(mod[3 * PIX4 + g]));
    x4[g] = round_bf16_4(x4[g] + modulated);
  }

  const float ss2 = dot(x4[0], x4[0]) + dot(x4[1], x4[1]) + dot(x4[2], x4[2]) + dot(x4[3], x4[3]);
  const float r2 = rsqrt(ss2 * (1.0f / float(PIX)) + final_eps);
  float4 f4[PIX4];
  for (int g = 0; g < PIX4; ++g) {
    f4[g] = round_bf16_4(x4[g] * r2 * tg_final_w[g]);
  }

  const uint hw = height * width;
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

_TYPE_NAMES = {torch.float32: "float", torch.bfloat16: "bfloat", torch.float16: "half"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_fp32(**tensors: torch.Tensor) -> None:
    for name, tensor in tensors.items():
        _require(tensor.dtype == torch.float32 and tensor.is_contiguous(), f"{name} must be contiguous FP32")


@cache
def _library():
    return torch.mps.compile_shader(_SOURCE)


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
    to MPS SDPA with zero copy.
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
    if x.device.type != "mps":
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
    name = f"qk_norm_rope_nhd_{_TYPE_NAMES[x.dtype]}_{_TYPE_NAMES[out.dtype]}"
    getattr(_library(), name)(
        x,
        out,
        weight,
        cis,
        tokens,
        out.shape[1],
        heads,
        offset,
        cis_offset,
        width,
        col_offset,
        float(eps),
        threads=[32, heads, batch * tokens],
        group_size=[32, min(8, heads), 1],
    )
    return out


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
) -> torch.Tensor:
    """``(rms_norm(x) * weight * (1 + scale) + shift).to(out_dtype)`` for ``x``: ``[B, N, D]``
    (including strided batch slices) and per-sample ``shift``/``scale``: ``[B, 1, D]``."""
    batch, tokens, width = x.shape
    if x.device.type != "mps":
        normed = torch.nn.functional.rms_norm(x.float(), (width,), weight, eps)
        return torch.addcmul(shift, normed, 1 + scale).to(out_dtype)
    _require(width % 128 == 0, "rms_norm_modulate needs width % 128 == 0")
    x_batch_stride = _row_contiguous_3d(x, "rms_norm_modulate input")
    _require_fp32(weight=weight)
    _require(weight.numel() == width, "rms_norm_modulate gain width mismatch")
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    shift, shift_stride = _per_batch(shift, batch, width)
    scale, scale_stride = _per_batch(scale, batch, width)
    if shift_stride != scale_stride:  # the kernel takes one stride
        shift, scale = shift.contiguous(), scale.contiguous()
        shift_stride = width
    name = f"rms_norm_modulate_{_TYPE_NAMES[x.dtype]}_{_TYPE_NAMES[out_dtype]}"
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
        normed = torch.nn.functional.rms_norm(branch.float(), (width,), weight, eps)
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
    getattr(_library(), f"gated_residual_rms_norm_{_TYPE_NAMES[branch.dtype]}")(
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
    slices, allocated if omitted) without re-reading ``residual`` from DRAM.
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
            and out.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr(),
            "gated_residual_norm_modulate_ out must be a distinct buffer matching residual",
        )
        out_batch_stride = _row_contiguous_3d(out, "out")
    gate, post_mod_stride = _per_batch(gate, batch, width)
    next_shift, next_shift_stride = _per_batch(next_shift, batch, width)
    next_scale, next_scale_stride = _per_batch(next_scale, batch, width)
    if next_shift_stride != next_scale_stride:
        next_shift, next_scale = next_shift.contiguous(), next_scale.contiguous()
        next_shift_stride = width
    name = f"gated_residual_norm_modulate_{_TYPE_NAMES[branch.dtype]}_{_TYPE_NAMES[out_dtype]}"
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
    return torch.nn.functional.rms_norm(pixels.float(), pixels.shape[-1:], weight, eps).to(pixels.dtype)


def pixel_embed_norm(
    x: torch.Tensor,
    embedder: torch.nn.Module,
    norm_weight: torch.Tensor,
    eps: float,
    pixel_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``pixels = embedder(x.to(pixel_dtype))`` and ``h = pixel_rms_norm(pixels, norm_weight, eps)``."""
    batch, channels, height, width = x.shape
    patch = embedder.patch_size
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
        return pixels, pixel_rms_norm(pixels, norm_weight, eps)
    _require_fp32(norm_weight=norm_weight)
    _require(norm_weight.numel() == PIXEL_WIDTH, "pixel_embed_norm gain width mismatch")
    h_patches, w_patches = height // patch, width // patch
    shape = (batch * h_patches * w_patches, patch * patch, PIXEL_WIDTH)
    pixels = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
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
    f = torch.nn.functional
    dtype = pixels.dtype
    scale1, shift1, scale2, shift2 = mods.float().chunk(4, dim=-1)
    modulated = (branch.float() * (1 + scale1) + shift1).to(dtype)
    x = (pixels.float() + modulated.float()).to(dtype)
    h = f.rms_norm(x.float(), x.shape[-1:], norm_weight, eps).to(dtype)
    a = f.linear(h.float(), fc1.weight.float(), fc1.bias.float()).to(dtype)
    g = f.gelu(a.float()).to(dtype)
    mlp = f.linear(g.float(), fc2.weight.float(), fc2.bias.float()).to(dtype)
    modulated = (mlp.float() * (1 + scale2) + shift2).to(dtype)
    pixels.copy_((x.float() + modulated.float()).to(dtype))
    return f.rms_norm(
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
    When ``out`` is given, writes the next block's normed input into it to reuse an
    existing buffer instead of allocating a fresh one.
    """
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
    tensors = (pixels, branch, mods, fc1.weight, fc1.bias, fc2.weight, fc2.bias)
    _require(
        all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in tensors),
        "pixel_mlp_ needs contiguous BF16 activations and MLP parameters",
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
            and out.data_ptr() != pixels.data_ptr()
            and out.data_ptr() != branch.data_ptr(),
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
) -> torch.Tensor:
    """Final post-modulated PiT block + ``final_layer.norm`` + ``final_layer.linear``
    + unpatchify directly into a contiguous FP32 ``[B, out_channels, H, W]`` image.

    Does not write updated ``pixels`` back to DRAM because the pixel stream is dead
    after the final block.
    """
    out_channels = head_linear.out_features
    height, width = grid[0] * patch, grid[1] * patch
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
        out = torch.nn.functional.linear(h.to(head_linear.weight.dtype), head_linear.weight, head_linear.bias)
        out = out.reshape(batch, grid[0], grid[1], patch, patch, out_channels).permute(0, 5, 1, 3, 2, 4)
        return out.to(dtype=torch.float32, memory_format=torch.contiguous_format).reshape(
            batch, out_channels, height, width
        )
    _require(
        pixels.shape[-1] == PIXEL_WIDTH
        and pixels.numel() == batch * height * width * PIXEL_WIDTH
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
        all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in tensors),
        "pixel_mlp_final needs contiguous BF16 activations and MLP/head parameters",
    )
    _require_fp32(norm_weight=norm_weight, final_norm_weight=final_norm_weight)
    _require(
        norm_weight.numel() == final_norm_weight.numel() == PIXEL_WIDTH,
        "pixel_mlp_final gain width mismatch",
    )
    n_pixels = pixels.numel() // PIXEL_WIDTH
    branch_pixels = branch.numel() // PIXEL_WIDTH
    _require(
        n_pixels < 2**31 and batch * out_channels * height * width < 2**31,
        "pixel_mlp_final exceeds 32-bit element indexing",
    )
    out_image = torch.empty((batch, out_channels, height, width), device=pixels.device, dtype=torch.float32)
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
        threads=launch_grid,
        group_size=256,
    )
    return out_image
