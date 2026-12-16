"""Inference-only forward pass over the weights of an upstream ``IrisDiT``.

Upstream runs the released model as FP32 master weights under BF16 autocast.
This module keeps norm gains, adaLN biases and the residual streams in FP32,
like that recipe, but evaluates the patch transformer's linear layers and
attention in FP16, which carries three more bits than BF16 (the linear layers
of the pixel stage and the text adapter stay BF16; see ``loading.linear_dtypes``;
attention everywhere uses ``attention_dtype``, FP16 by default). Elementwise
work is fused and rounded less often than under autocast (see ``kernels``),
so results are closer to an FP32 forward than the upstream recipe, not
bit-identical to it. The computation is restructured for Apple GPUs:

- the text adapter depends only on the prompt and runs once per prompt, not
  once per sampling step;
- the shared adaLN cores run once per step instead of once per block;
- QK-RMSNorm + RoPE runs in token-major layout (in place on single-stream Q/K),
  feeding MPS SDPA directly without head-layout copies;
- attention output transpose + sigmoid gate + multiply and SwiGLU SiLU*mul run
  in place in fused Metal kernels;
- each branch's post-norm + gated residual and the next branch's input norm +
  modulation are fused in a single register-cached Metal kernel, and text + image
  residuals share one pre-allocated buffer from block 0 to avoid concatenation;
- pixel embedding + first pixel norm, folded PiT ``attn.proj`` + ``expand``,
  per-pixel PiT MLP blocks, and the final PiT block + output head + unpatchify
  run in fused Metal kernels;
- CFG pairs sharing identical noisy image and timestep reuse the symmetric
  prefixes (patch embedding, block-0 image projections, pixel embedding and
  block-0 pixel attention).
"""

import inspect
import threading

import torch
import torch.nn.functional as F
from torch import nn

from iris3b.models.blocks.mmdit import MMDiTBlock
from iris3b.models.blocks.pit import PiTBlock
from iris3b.models.blocks.single_stream import SingleStreamBlock
from iris3b.models.dit import IrisDiT
from iris3b.nn.embeddings import (
    LayerwiseTextEmbedder,
    TextEmbedder,
    TransformerTextEmbedder,
    trim_shape_cache,
)
from iris3b.nn.norms import RMSNorm
from iris3b.nn.rope import rope_1d, rope_2d
from iris_metal import kernels
from iris_metal.kernels import (
    HEAD_DIM,
    gated_attn_transpose_,
    gated_residual_norm_modulate_,
    gated_residual_rms_norm_,
    pixel_embed_norm,
    pixel_mlp_,
    pixel_mlp_final,
    qk_norm_rope_nhd,
    qk_norm_rope_pair,
    rms_norm_modulate,
    swiglu_up_nax,
)
from iris_metal.kernels import (
    flash_attn_gqa_gated as _default_flash_attn,
)


def linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    """Linear in the weight dtype, i.e. autocast's matmul precision."""
    return F.linear(x.to(layer.weight.dtype), layer.weight, layer.bias)


def _linear_into(x: torch.Tensor, layer: nn.Linear, dst: torch.Tensor) -> None:
    """Write ``linear(x, layer)`` into ``dst`` without an intermediate buffer when eligible."""
    if dst.dtype == layer.weight.dtype and dst.is_contiguous() and x.is_contiguous():
        rows = x.flatten(0, -2).to(dst.dtype)
        out = dst.flatten(0, -2)
        if layer.bias is None:
            torch.mm(rows, layer.weight.t(), out=out)
        else:
            torch.addmm(layer.bias, rows, layer.weight.t(), out=out)
    else:
        dst.copy_(linear(x, layer))


def swiglu(x: torch.Tensor, mlp: nn.Module) -> torch.Tensor:
    """Consume the modulated input. Both projections finish reading it before w2."""
    hidden = swiglu_up_nax(
        x.to(mlp.w1.weight.dtype),
        mlp.w1.weight,
        mlp.w3.weight,
        b1=mlp.w1.bias,
        b3=mlp.w3.bias,
    )
    _linear_into(hidden, mlp.w2, x)
    return x


def _add_mod_bias(core: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Add a per-block bias while keeping batch-broadcast stride 0 for CFG."""
    if core.shape[0] > 1 and core.stride(0) == 0:
        return (core[:1] + bias).expand(core.shape[0], -1, -1)
    return core + bias


def _compact_pad_prefix(states: torch.Tensor, mask: torch.Tensor | None, n_total: int) -> int | None:
    """Return ``k`` when every position ``>= k`` is a zero-state pad token and at least
    two pad positions can be collapsed into one representative; else ``None``.

    Inspects CPU tensors only so calling it never triggers a GPU synchronization.
    """
    if (
        n_total < 2
        or states.device.type != "cpu"
        or mask is None
        or mask.device.type != "cpu"
        or mask.ndim != 2
        or mask.shape[0] != states.shape[0]
        or mask.shape[1] < n_total
    ):
        return None
    any_real = mask[:, :n_total].bool().any(dim=0)
    real_idx = any_real.nonzero(as_tuple=False)
    k = int(real_idx[-1].item()) + 1 if real_idx.numel() > 0 else 0
    if n_total - k < 2:
        return None
    if states[:, k:n_total].any():
        return None
    return k


class RopeTable:
    """FP32 interleaved ``(cos, sin)`` table for ``[text | image]`` token order."""

    def __init__(self, cis: torch.Tensor):
        self.cis = cis.contiguous()

    @classmethod
    def from_complex(cls, *tables: torch.Tensor, device: torch.device) -> "RopeTable":
        return cls(torch.view_as_real(torch.cat(tables)).to(device))


def check_supported(dit: IrisDiT) -> None:
    """Reject topologies and parameter dtypes the fused forward does not handle."""
    cfg = dit.cfg
    requirements = {
        "a pixel stage with post-modulated blocks": cfg.pixel.enabled and cfg.pixel.modulation == "post",
        "shared_bias modulation with a dual-stream prefix": cfg.modulation == "shared_bias"
        and cfg.dual_depth > 0,
        "a single-stream final block": isinstance(dit.blocks[-1], SingleStreamBlock),
        "grouped-query, gated, sandwich-normed, QK-normed attention": (
            cfg.num_kv_heads is not None
            and cfg.num_kv_heads < cfg.num_heads
            and cfg.gated_attention
            and cfg.sandwich_norm
            and cfg.qk_norm
        ),
        f"{HEAD_DIM}-wide attention heads": (
            cfg.hidden_size // cfg.num_heads == HEAD_DIM
            and cfg.pixel.attn_hidden_size // cfg.pixel.num_heads == HEAD_DIM
        ),
        "a masked text adapter with text RoPE and position table": (
            cfg.text_adapter != "linear" and cfg.text_rope and cfg.text_abs_pos_embed
        ),
    }
    missing = [name for name, ok in requirements.items() if not ok]
    if missing:
        raise ValueError(f"MetalIris supports the released Iris-3B topology; this model lacks {missing}")

    # the Metal kernels read norm gains, adaLN biases and tables as FP32
    linear_params = {id(p) for m in dit.modules() if isinstance(m, nn.Linear) for p in m.parameters()}
    for name, param in dit.named_parameters():
        if id(param) not in linear_params and param.dtype != torch.float32:
            raise ValueError(f"{name} is {param.dtype}, expected FP32; load weights with load_dit")


def require_finite(result: torch.Tensor) -> torch.Tensor:
    """Raise rather than let an overflowed result become a black image.

    Every FP16 activation measured on the benchmark prompts stays below 4% of the FP16 range;
    checked once per result, so the denoising loop itself never synchronizes.
    """
    if not torch.isfinite(result).all():
        raise FloatingPointError("the model produced non-finite values; please report the input and settings")
    return result


class MetalIris:
    """Velocity predictor ``(x, t, text) -> v`` for a loaded ``IrisDiT``.

    ``text`` is the output of :meth:`encode_text`, not raw encoder states. The
    compute dtype of each part follows its weights (see ``loading.linear_dtypes``).
    """

    def __init__(
        self,
        dit: IrisDiT,
        attention_dtype: torch.dtype | None = None,
        *,
        release_folded: bool = False,
    ):
        check_supported(dit)
        cfg = dit.cfg
        self.dit = dit
        self.cfg = cfg
        self.device = dit.s_embedder.proj.weight.device
        self.dtype = dit.s_embedder.proj.weight.dtype  # the patch transformer
        self.pixel_dtype = dit.final_layer.linear.weight.dtype
        self.text_dtype = next(m.weight.dtype for m in dit.y_embedder.modules() if isinstance(m, nn.Linear))
        self.attention_dtype = attention_dtype or self.dtype
        self._forward_lock = threading.Lock()
        self._tokens: torch.Tensor | None = None
        self._ropes: dict[tuple[int, int], tuple[RopeTable, RopeTable]] = {}
        self._pit_out: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        with torch.no_grad():
            for block in dit.pixel_blocks:
                w_proj = block.attn.proj.weight.float()
                w_exp = block.expand.weight.float()
                w_fused = (w_exp @ w_proj).to(self.pixel_dtype).contiguous()
                b_fused = None
                if block.attn.proj.bias is not None:
                    b_fused = w_exp @ block.attn.proj.bias.float()
                if block.expand.bias is not None:
                    b_exp = block.expand.bias.float()
                    b_fused = b_exp if b_fused is None else b_fused + b_exp
                if b_fused is not None:
                    b_fused = b_fused.to(self.pixel_dtype).contiguous()
                self._pit_out.append((w_fused, b_fused))
                if release_folded:
                    block.attn.proj.register_parameter("weight", None)
                    block.attn.proj.register_parameter("bias", None)
                    block.expand.register_parameter("weight", None)
                    block.expand.register_parameter("bias", None)

    # -- conditioning ------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encoder states ``[B, T, layers, dim]`` -> trunk text tokens ``[B, T, D]`` (FP32).

        The adapter is evaluated with the upstream modules under autocast, the
        same arithmetic as the reference sampler, once per prompt. Trailing
        zero-state pad tokens are pad-equivariant in ``y_embedder`` (no RoPE or
        positional embedding before ``y_pos_embedding``), so they collapse to
        one representative pad token and expand back before adding
        ``y_pos_embedding``.
        """
        dit, n = self.dit, self.cfg.text_len
        n_total = min(states.shape[1], n)
        embedder = dit.y_embedder
        needs_mask = not isinstance(embedder, TextEmbedder)
        compact_k = (
            _compact_pad_prefix(states, mask, n_total)
            if isinstance(embedder, (LayerwiseTextEmbedder, TransformerTextEmbedder, TextEmbedder))
            else None
        )
        low_precision = self.text_dtype != torch.float32
        with torch.autocast(self.device.type, dtype=self.text_dtype, enabled=low_precision):
            # FP32 states, as the reference sampler casts them to the weight dtype
            if compact_k is not None:
                s_in = states[:, : compact_k + 1].to(self.device, torch.float32)
                tokens = (
                    embedder(s_in, mask[:, : compact_k + 1].to(self.device)) if needs_mask else embedder(s_in)
                )
                pad_tok = tokens[:, compact_k : compact_k + 1].expand(-1, n_total - compact_k, -1)
                tokens = pad_tok if compact_k == 0 else torch.cat([tokens[:, :compact_k], pad_tok], dim=1)
            else:
                s_in = states[:, :n_total].to(self.device, torch.float32)
                tokens = embedder(s_in, mask[:, :n_total].to(self.device)) if needs_mask else embedder(s_in)
        tokens = tokens.float()
        if dit.y_pos_embedding is not None:
            return tokens + dit.y_pos_embedding[:, : tokens.shape[1]].float()
        return tokens.contiguous()

    def _rope(self, grid: tuple[int, int], n_text: int) -> tuple[RopeTable, RopeTable]:
        """(trunk ``[text | image]`` table, pixel-stage image table) for a patch grid."""
        key = (grid, n_text)
        if key not in self._ropes:
            cfg = self.cfg
            image = rope_2d(
                HEAD_DIM,
                *grid,
                theta=cfg.rope_theta,
                scale=cfg.rope_scale,
                aspect=cfg.rope_aspect,
                frame_pairs=cfg.rope_frame_pairs,
                frame_theta=cfg.rope_frame_theta,
            )
            pixel = rope_2d(
                cfg.pixel.attn_hidden_size // cfg.pixel.num_heads,
                *grid,
                theta=cfg.rope_theta,
                scale=cfg.rope_scale,
                aspect=cfg.rope_aspect,
            )
            text = rope_1d(HEAD_DIM, n_text, theta=cfg.text_rope_theta)
            trim_shape_cache(self._ropes)
            self._ropes[key] = (
                RopeTable.from_complex(text, image, device=self.device),
                RopeTable.from_complex(pixel, device=self.device),
            )
        return self._ropes[key]

    def clear_caches(self) -> None:
        with self._forward_lock:
            self._tokens = None
            self._ropes.clear()
            for name in ("_pos_1d_cache", "_pos_cache"):
                getattr(self.dit.pixel_embedder, name, {}).clear()

    # -- forward -----------------------------------------------------------
    @torch.no_grad()
    def __call__(self, x: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, 3, H, W]``; ``t``: model time ``[B]``; returns FP32 velocity."""
        # One residual workspace per engine. No returned tensor aliases it.
        with self._forward_lock:
            return self._forward(x, t, text)

    def _forward(self, x: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        dit, p = self.dit, self.cfg.patch_size
        batch, channels, height, width = x.shape
        if height % p or width % p:
            raise ValueError(f"input {height}x{width} is not divisible by patch_size {p}")
        grid = (height // p, width // p)
        n_text = text.shape[1]
        rope, pixel_rope = self._rope(grid, n_text)

        # CFG steps constructed via expand(2, ...) share identical noisy x and t
        # across both batch rows with zero GPU sync.
        cfg_shared = batch == 2 and x.stride(0) == 0 and t.stride(0) == 0
        x_in = x[:1].contiguous() if cfg_shared else x
        x_batch = 1 if cfg_shared else batch

        n_img = grid[0] * grid[1]
        patches = x_in.reshape(x_batch, channels, grid[0], p, grid[1], p).permute(0, 2, 4, 1, 3, 5)
        image_init = linear(patches.reshape(x_batch, n_img, -1), dit.s_embedder.proj)

        del patches
        t_emb = dit.t_embedder(t[:1] if cfg_shared else t)  # [B or 1, 1, D] in the trunk dtype
        cond = F.silu(t_emb)
        cores = {name: linear(cond, core) for name, core in dit.modulation_cores.items()}
        if cfg_shared:
            t_emb = t_emb.expand(2, -1, -1)
            cores = {name: core.expand(2, -1, -1) for name, core in cores.items()}

        # One pre-allocated FP32 residual buffer for [text | image] eliminates the
        # dual->single torch.cat and keeps caller-owned `text` untouched.
        shape = (batch, n_text + n_img, self.cfg.hidden_size)
        if self._tokens is None or self._tokens.shape != shape or self._tokens.device != self.device:
            self._tokens = None
            # Tasks may run under inference_mode and later reuse the same engine under no_grad.
            with torch.inference_mode(False):
                self._tokens = torch.empty(shape, device=self.device, dtype=torch.float32)
        tokens = self._tokens
        text_stream = tokens[:, :n_text]
        image_stream = tokens[:, n_text:]
        text_stream.copy_(text)
        image_stream.copy_(image_init)
        del image_init, cond

        blocks = dit.blocks
        b0 = blocks[0]
        mods_x = _add_mod_bias(cores["adaln_img"], b0.adaln_img.bias).chunk(6, dim=-1)
        mods_y = _add_mod_bias(cores["adaln_txt"], b0.adaln_txt.bias).chunk(6, dim=-1)
        hy = self._norm_modulate(text_stream, b0.norm_y1, mods_y[0], mods_y[1])
        if cfg_shared:
            hx = self._norm_modulate(image_stream[:1], b0.norm_x1, mods_x[0][:1], mods_x[1][:1])
        else:
            hx = self._norm_modulate(image_stream, b0.norm_x1, mods_x[0], mods_x[1])
        h_single: torch.Tensor | None = None
        s_mods: tuple[torch.Tensor, ...] | None = None

        for i, block in enumerate(blocks):
            if isinstance(block, MMDiTBlock):
                next_block = blocks[i + 1]
                if isinstance(next_block, MMDiTBlock):
                    next_mods_x = _add_mod_bias(cores["adaln_img"], next_block.adaln_img.bias).chunk(
                        6, dim=-1
                    )
                    next_mods_y = _add_mod_bias(cores["adaln_txt"], next_block.adaln_txt.bias).chunk(
                        6, dim=-1
                    )
                    hx, hy = self._dual_block(
                        block,
                        image_stream,
                        text_stream,
                        hx,
                        hy,
                        mods_x,
                        mods_y,
                        rope,
                        next_block,
                        next_mods_x,
                        next_mods_y,
                        shared_image=cfg_shared and i == 0,
                    )
                    mods_x, mods_y = next_mods_x, next_mods_y
                else:
                    s_mods = _add_mod_bias(cores["adaln_img"], next_block.adaln.bias).chunk(6, dim=-1)
                    h_single = self._dual_block(
                        block,
                        image_stream,
                        text_stream,
                        hx,
                        hy,
                        mods_x,
                        mods_y,
                        rope,
                        next_block,
                        s_mods,
                        None,
                        shared_image=cfg_shared and i == 0,
                    )
                    del hx, hy, mods_x, mods_y
                    projection = torch.empty_like(h_single)
                continue
            last = i == len(blocks) - 1
            if last:
                self._single_block(block, tokens, h_single, projection, s_mods, n_text, rope, image_only=True)
            else:
                next_block = blocks[i + 1]
                next_s_mods = _add_mod_bias(cores["adaln_img"], next_block.adaln.bias).chunk(6, dim=-1)
                self._single_block(
                    block,
                    tokens,
                    h_single,
                    projection,
                    s_mods,
                    n_text,
                    rope,
                    image_only=False,
                    next_block=next_block,
                    next_mods=next_s_mods,
                )
                h_single, projection = projection, h_single
                s_mods = next_s_mods

        del h_single, projection, cores, s_mods
        s_cond = F.silu(t_emb + image_stream, inplace=True).to(self.pixel_dtype).reshape(batch * n_img, -1)
        del t_emb
        return self._pixel_stage(x_in, s_cond, tokens, pixel_rope, grid, cfg_shared)

    def _pixel_stage(
        self,
        x_in: torch.Tensor,
        s_cond: torch.Tensor,
        tokens: torch.Tensor,
        pixel_rope: RopeTable,
        grid: tuple[int, int],
        cfg_shared: bool,
    ) -> torch.Tensor:
        dit, p = self.dit, self.cfg.patch_size
        batch, n_img = tokens.shape[0], grid[0] * grid[1]
        height, width = x_in.shape[-2:]
        pixel_blocks = dit.pixel_blocks
        pixels, h = pixel_embed_norm(
            x_in,
            dit.pixel_embedder,
            pixel_blocks[0].norm1.weight,
            pixel_blocks[0].norm1.eps,
            self.pixel_dtype,
        )
        # Whole patch rows allow the existing final kernel to unpatchify each strip.
        # Keep the two CFG rows separate so the shared branch always indexes batch 0.
        rows = max(1, self.PIXEL_TILE_PATCHES // grid[1])
        # Reference kernels (including CPU BLAS) can round differently if the
        # matrix height changes. Preserve their full batch shape.
        tiled = (
            self.device.type == "mps"
            and self.pixel_dtype == torch.bfloat16
            and batch * n_img > self.PIXEL_TILE_PATCHES
        )
        group = n_img if tiled else batch * n_img
        tile_size = min(rows, grid[0]) * grid[1] if tiled else group
        # s_cond owns its storage. The residual stream is now dead, so lease its
        # bytes to adaLN until the next forward overwrites the whole stream.
        elements = tile_size * pixel_blocks[0].adaln.out_features
        storage = tokens.view(self.pixel_dtype).flatten()
        if storage.numel() >= elements:
            scratch = storage[:elements].view(tile_size, -1)
        else:
            scratch = s_cond.new_empty(tile_size, pixel_blocks[0].adaln.out_features)
        # Newer kernels can scatter a strip directly into the full image.
        direct = tiled and {"patch_offset", "out"} <= inspect.signature(pixel_mlp_final).parameters.keys()
        for i, block in enumerate(pixel_blocks):
            if block.modulation != "post":
                raise ValueError("MetalIris supports post-modulated PiT blocks only")
            last = i == len(pixel_blocks) - 1
            shared = cfg_shared and i == 0
            branch = self._pixel_attn(i, block, h, 1 if shared else batch, grid, pixel_rope)
            if shared:
                pixels = pixels.repeat(2, 1, 1)
            if last:
                del h
                if tiled:
                    image = x_in.new_empty(
                        batch, dit.final_layer.linear.out_features, height, width, dtype=torch.float32
                    )
            else:
                if shared:
                    h = torch.empty_like(pixels)
                next_norm = pixel_blocks[i + 1].norm1
            for start in range(0, batch * n_img, group):
                for offset in range(0, group, tile_size):
                    count = min(tile_size, group - offset)
                    tile = slice(start + offset, start + offset + count)
                    _linear_into(s_cond[tile], block.adaln, scratch[:count])
                    mods = scratch[:count].unflatten(1, (block.pixels_per_patch, -1))
                    args = (
                        pixels[tile],
                        branch[offset : offset + count] if shared else branch[tile],
                        mods,
                        block.norm2.weight,
                        block.mlp.fc1,
                        block.mlp.fc2,
                    )
                    if last:
                        output = {"patch_offset": tile.start, "out": image} if direct else {}
                        strip = pixel_mlp_final(
                            *args,
                            dit.final_layer.norm.weight,
                            dit.final_layer.linear,
                            block.norm2.eps,
                            dit.final_layer.norm.eps,
                            batch=1 if tiled and not direct else batch,
                            grid=(count // grid[1], grid[1]) if tiled and not direct else grid,
                            patch=p,
                            **output,
                        )
                        if not tiled:
                            return strip
                        if not direct:
                            top = offset // grid[1] * p
                            image[start // n_img, :, top : top + strip.shape[2]].copy_(strip[0])
                        del strip
                    else:
                        pixel_mlp_(
                            *args,
                            next_norm.weight,
                            block.norm2.eps,
                            next_eps=next_norm.eps,
                            out=h[tile],
                        )
                    del args, mods
            del branch
            if last:
                return image
        raise RuntimeError("pixel_blocks must be non-empty")

    # At the released 16x16 patch size each BF16 adaLN row is 32 KiB.
    PIXEL_TILE_PATCHES = 256

    # -- blocks ------------------------------------------------------------
    def _norm_modulate(
        self, x: torch.Tensor, norm: RMSNorm, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return rms_norm_modulate(x, norm.weight, shift, scale, norm.eps, self.dtype)

    @staticmethod
    def _residual(residual: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor, norm: RMSNorm) -> None:
        gated_residual_rms_norm_(residual, branch, norm.weight, gate, norm.eps)

    def _residual_norm_modulate(
        self,
        residual: torch.Tensor,
        gate: torch.Tensor,
        branch: torch.Tensor,
        post_norm: RMSNorm,
        next_norm: RMSNorm,
        next_shift: torch.Tensor,
        next_scale: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return gated_residual_norm_modulate_(
            residual,
            branch,
            post_norm.weight,
            gate,
            post_norm.eps,
            next_norm.weight,
            next_shift,
            next_scale,
            next_norm.eps,
            self.dtype,
            out=out,
        )

    def _heads_nhd(
        self, projection: torch.Tensor, norm: RMSNorm, rope: RopeTable, heads: int, **kwargs
    ) -> torch.Tensor:
        return qk_norm_rope_nhd(
            projection,
            norm.weight,
            rope.cis,
            norm.eps,
            heads,
            out_dtype=self.attention_dtype,
            **kwargs,
        )

    def _sdpa(self, q_nhd: torch.Tensor, k_nhd: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``q_nhd``: ``[B, N_q, H, 128]``; ``k_nhd``: ``[B, N_kv, H_kv, 128]``;
        ``v``: ``[B, N_kv, H_kv*128]``. Returns ``[B, H, N_q, 128]``."""
        kv_heads = k_nhd.shape[2]
        v_nhd = v.unflatten(2, (kv_heads, HEAD_DIM))
        if v_nhd.dtype != k_nhd.dtype:
            v_nhd = v_nhd.to(k_nhd.dtype)
        return F.scaled_dot_product_attention(
            q_nhd.transpose(1, 2),
            k_nhd.transpose(1, 2),
            v_nhd.transpose(1, 2),
            enable_gqa=kv_heads != q_nhd.shape[2],
        )

    def _merge_heads(self, out: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        batch, heads, tokens, _ = out.shape
        merged = out.new_empty(batch, tokens, heads, HEAD_DIM, dtype=target_dtype).copy_(out.transpose(1, 2))
        return merged.flatten(2)

    def _gate_and_merge(
        self, attn_out: torch.Tensor, gate_logits: torch.Tensor, token_offset: int = 0
    ) -> torch.Tensor:
        fused = gated_attn_transpose_(gate_logits, attn_out, token_offset=token_offset)
        if fused is not None:
            return fused
        n_out = gate_logits.shape[1]
        sliced = attn_out[:, :, token_offset : token_offset + n_out]
        return self._merge_heads(sliced, self.dtype) * torch.sigmoid(gate_logits)

    def _dual_block(
        self,
        block: MMDiTBlock,
        x: torch.Tensor,
        y: torch.Tensor,
        hx: torch.Tensor,
        hy: torch.Tensor,
        mods_x: tuple[torch.Tensor, ...],
        mods_y: tuple[torch.Tensor, ...],
        rope: RopeTable,
        next_block: MMDiTBlock | SingleStreamBlock,
        next_mods_x: tuple[torch.Tensor, ...],
        next_mods_y: tuple[torch.Tensor, ...] | None,
        *,
        shared_image: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Updates FP32 image ``x`` and text ``y`` streams in place and returns
        the next block's modulated attention input(s)."""
        _, _, xg1, xs2, xc2, xg2 = mods_x
        _, _, yg1, ys2, yc2, yg2 = mods_y
        attn = block.attn
        n_text, n_tokens = y.shape[1], y.shape[1] + x.shape[1]

        batch = x.shape[0]
        q = x.new_empty(batch, n_tokens, attn.num_heads, HEAD_DIM, dtype=self.attention_dtype)
        k = x.new_empty(batch, n_tokens, attn.num_kv_heads, HEAD_DIM, dtype=self.attention_dtype)
        v = x.new_empty(batch, n_tokens, attn.num_kv_heads * HEAD_DIM, dtype=self.attention_dtype)
        self._heads_nhd(
            linear(hy, attn.q_proj_y), attn.q_norm_y, rope, attn.num_heads, out=q, offset=0, cis_offset=0
        )
        self._heads_nhd(
            linear(hy, attn.k_proj_y), attn.k_norm_y, rope, attn.num_kv_heads, out=k, offset=0, cis_offset=0
        )
        _linear_into(hy, attn.v_proj_y, v[:, :n_text])

        if shared_image:
            self._heads_nhd(
                linear(hx, attn.q_proj_x),
                attn.q_norm_x,
                rope,
                attn.num_heads,
                out=q[:1],
                offset=n_text,
                cis_offset=n_text,
            )
            self._heads_nhd(
                linear(hx, attn.k_proj_x),
                attn.k_norm_x,
                rope,
                attn.num_kv_heads,
                out=k[:1],
                offset=n_text,
                cis_offset=n_text,
            )
            q[1, n_text:].copy_(q[0, n_text:])
            k[1, n_text:].copy_(k[0, n_text:])
            _linear_into(hx, attn.v_proj_x, v[:1, n_text:])
            v[1, n_text:].copy_(v[0, n_text:])
            gate_x_logits = linear(hx, block.attn_gate_x).repeat(2, 1, 1)
        else:
            self._heads_nhd(
                linear(hx, attn.q_proj_x),
                attn.q_norm_x,
                rope,
                attn.num_heads,
                out=q,
                offset=n_text,
                cis_offset=n_text,
            )
            self._heads_nhd(
                linear(hx, attn.k_proj_x),
                attn.k_norm_x,
                rope,
                attn.num_kv_heads,
                out=k,
                offset=n_text,
                cis_offset=n_text,
            )
            _linear_into(hx, attn.v_proj_x, v[:, n_text:])
            gate_x_logits = linear(hx, block.attn_gate_x)

        gate_y_logits = linear(hy, block.attn_gate_y)
        flash = getattr(kernels, "flash_attn_gqa_gated", None)
        if flash is _default_flash_attn:
            out_y, out_x = flash(q, k, v, gate_y=gate_y_logits, gate_x=gate_x_logits)
        else:
            out = (
                flash(q, k, v, torch.cat((gate_y_logits, gate_x_logits), dim=1))
                if flash is not None
                else None
            )
            if out is None:
                out = self._sdpa(q, k, v)
                out_x = self._gate_and_merge(out, gate_x_logits, token_offset=n_text)
                out_y = self._gate_and_merge(out, gate_y_logits)
            else:
                out_y, out_x = out[:, :n_text].contiguous(), out[:, n_text:].contiguous()
            del out
        del q, k, v, gate_x_logits, gate_y_logits
        hx2 = self._residual_norm_modulate(
            x,
            xg1,
            linear(out_x, attn.proj_x),
            block.attn_post_norm_x,
            block.norm_x2,
            xs2,
            xc2,
            out=None if shared_image else hx,
        )
        hy2 = self._residual_norm_modulate(
            y, yg1, linear(out_y, attn.proj_y), block.attn_post_norm_y, block.norm_y2, ys2, yc2, out=hy
        )
        del out_x, out_y
        mlp_x = swiglu(hx2, block.mlp_x)
        mlp_y = swiglu(hy2, block.mlp_y)
        if isinstance(next_block, MMDiTBlock):
            assert next_mods_y is not None
            next_hx = self._residual_norm_modulate(
                x, xg2, mlp_x, block.mlp_post_norm_x, next_block.norm_x1, next_mods_x[0], next_mods_x[1]
            )
            next_hy = self._residual_norm_modulate(
                y, yg2, mlp_y, block.mlp_post_norm_y, next_block.norm_y1, next_mods_y[0], next_mods_y[1]
            )
            return next_hx, next_hy
        next_h = torch.empty((batch, n_tokens, x.shape[-1]), device=x.device, dtype=self.dtype)
        self._residual_norm_modulate(
            y,
            yg2,
            mlp_y,
            block.mlp_post_norm_y,
            next_block.norm1,
            next_mods_x[0],
            next_mods_x[1],
            out=next_h[:, :n_text],
        )
        self._residual_norm_modulate(
            x,
            xg2,
            mlp_x,
            block.mlp_post_norm_x,
            next_block.norm1,
            next_mods_x[0],
            next_mods_x[1],
            out=next_h[:, n_text:],
        )
        return next_h

    def _single_block(
        self,
        block: SingleStreamBlock,
        tokens: torch.Tensor,
        h: torch.Tensor,
        projection: torch.Tensor,
        mods: tuple[torch.Tensor, ...],
        n_text: int,
        rope: RopeTable,
        *,
        image_only: bool,
        next_block: SingleStreamBlock | None = None,
        next_mods: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """``tokens``: FP32 ``[B, T + L, D]``, updated in place. With ``image_only``
        the text rows still feed attention but only the image slice is updated."""
        _, _, g1, s2, c2, g2 = mods
        inplace_qk = self.dtype == self.attention_dtype
        active_tokens = tokens[:, n_text:] if image_only else tokens
        active = h[:, n_text:].contiguous() if image_only else h
        # Q dies after attention. Reuse its storage for the projected branch,
        # then write the two modulated activations back into the consumed buffers.
        if image_only:
            projection = projection.flatten()[: active.numel()].view_as(active)
        _linear_into(active, block.q_proj, projection)
        q = self._heads_nhd(
            projection,
            block.q_norm,
            rope,
            block.num_heads,
            cis_offset=n_text if image_only else 0,
            inplace=inplace_qk,
        )
        k = self._heads_nhd(
            linear(h, block.k_proj), block.k_norm, rope, block.num_kv_heads, inplace=inplace_qk
        )
        v = linear(h, block.v_proj)
        gate = linear(active, block.attn_gate)
        flash = getattr(kernels, "flash_attn_gqa_gated", None)
        out = flash(q, k, v, gate) if flash is not None else None
        if out is None:
            out = self._gate_and_merge(self._sdpa(q, k, v), gate)
        del q, k, v, gate
        _linear_into(out, block.attn_proj, projection)
        del out
        h2 = self._residual_norm_modulate(
            active_tokens, g1, projection, block.attn_post_norm, block.norm2, s2, c2, out=active
        )
        mlp = swiglu(h2, block.mlp)
        if next_block is not None and next_mods is not None:
            self._residual_norm_modulate(
                active_tokens,
                g2,
                mlp,
                block.mlp_post_norm,
                next_block.norm1,
                next_mods[0],
                next_mods[1],
                out=projection,
            )
        else:
            self._residual(active_tokens, g2, mlp, block.mlp_post_norm)

    def _pixel_attn(
        self,
        block_idx: int,
        block: PiTBlock,
        h: torch.Tensor,
        batch: int,
        grid: tuple[int, int],
        rope: RopeTable,
    ) -> torch.Tensor:
        n_patches = grid[0] * grid[1]
        h_grid = h.reshape(batch, n_patches, -1)
        attn = block.attn
        qkv = linear(linear(h_grid, block.compress), attn.qkv)
        width = attn.num_heads * HEAD_DIM
        q, k = qk_norm_rope_pair(
            qkv,
            attn.q_norm.weight,
            attn.k_norm.weight,
            rope.cis,
            attn.q_norm.eps,
            attn.k_norm.eps,
            attn.num_heads,
            attn.num_heads,
            k_col_offset=width,
            out_dtype=self.attention_dtype,
        )
        flash = getattr(kernels, "flash_attn_gqa_gated", None)
        if flash is _default_flash_attn:
            merged = flash(q, k, qkv[..., 2 * width :], out_dtype=self.pixel_dtype)
            del qkv, q, k
        else:
            sdpa_out = self._sdpa(q, k, qkv[..., 2 * width :])
            del qkv, q, k
            merged = self._merge_heads(sdpa_out, self.pixel_dtype)
        w_fused, b_fused = self._pit_out[block_idx]
        return F.linear(merged, w_fused, b_fused).reshape_as(h)
