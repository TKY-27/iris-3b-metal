"""Single-stream block: text and image share one set of weights.

Text and image tokens are concatenated and share attention, MLP, norms, and
adaLN weights. Optional grouped-query attention reduces KV projections,
sigmoid gating controls the content-dependent attention branch, and sandwich
RMSNorm normalizes each branch before it enters the residual stream.
"""

import torch
from torch import nn

from iris3b.nn.attention import scaled_dot_product
from iris3b.nn.mlp import SwiGLU, autocast_operand
from iris3b.nn.modulation import (
    ModulationBuilder,
    gated_attn_transpose_,
    gated_norm_residual,
    norm_modulate_operand,
    qk_norm_rope_operand,
)
from iris3b.nn.norms import RMSNorm
from iris3b.nn.rope import apply_rope
from iris3b.registry import BLOCKS


@BLOCKS.register("single_stream")
class SingleStreamBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        attn_backend: str = "sdpa",
        modulation: ModulationBuilder | None = None,
        num_kv_heads: int | None = None,
        gated_attention: bool = False,
        sandwich_norm: bool = False,
        text_out: bool = True,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} not divisible by query heads {num_heads}")
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if num_kv_heads <= 0 or num_heads % num_kv_heads:
            raise ValueError(f"query heads {num_heads} must be divisible by positive KV heads {num_kv_heads}")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.backend = attn_backend
        self.norm1 = RMSNorm(dim, eps=norm_eps)
        self.norm2 = RMSNorm(dim, eps=norm_eps)
        if num_kv_heads == num_heads:
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.q_proj = self.k_proj = self.v_proj = None
        else:
            kv_dim = num_kv_heads * self.head_dim
            self.qkv = None
            self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.k_proj = nn.Linear(dim, kv_dim, bias=qkv_bias)
            self.v_proj = nn.Linear(dim, kv_dim, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else nn.Identity()
        self.attn_gate = nn.Linear(dim, dim, bias=False) if gated_attention else None
        self.attn_proj = nn.Linear(dim, dim, bias=True)
        self.attn_post_norm = RMSNorm(dim, eps=norm_eps) if sandwich_norm else nn.Identity()
        self.mlp = SwiGLU(dim, mlp_ratio)
        self.mlp_post_norm = RMSNorm(dim, eps=norm_eps) if sandwich_norm else nn.Identity()
        self.adaln = (modulation or ModulationBuilder(dim))("shared")
        # text and image share every weight here, so dropping the text output
        # removes no parameters; it only skips the shared output projection and
        # MLP over the text rows, whose results the model discards anyway.
        self.text_out = text_out

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        cond: torch.Tensor,
        rope_img: torch.Tensor,
        rope_txt: torch.Tensor | None = None,
        shared_modulation: dict[nn.Linear, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``cond``: [B, 1, D]. The returned text stream is the untouched input
        when ``text_out`` is False."""
        n_txt = y.shape[1]
        tokens = self.forward_joint(
            torch.cat([y, x], dim=1), n_txt, cond, rope_img, rope_txt, shared_modulation
        )
        if not self.text_out:
            return tokens, y
        return tokens[:, n_txt:], tokens[:, :n_txt]

    def forward_joint(
        self,
        tokens: torch.Tensor,
        n_txt: int,
        cond: torch.Tensor,
        rope_img: torch.Tensor,
        rope_txt: torch.Tensor | None = None,
        shared_modulation: dict[nn.Linear, torch.Tensor] | None = None,
        *,
        rope_joint: torch.Tensor | None = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """``tokens``: [B, T + L, D], text rows first. Returns them updated, or
        only the image rows when ``text_out`` is False."""
        batch, n_tokens, dim = tokens.shape
        mods = (
            self.adaln(cond)
            if shared_modulation is None
            else shared_modulation[self.adaln.core] + self.adaln.bias
        )
        (s1, c1, g1, s2, c2, g2) = mods.chunk(6, dim=-1)

        h = norm_modulate_operand(self.norm1, tokens, s1, c1, operand=autocast_operand)
        if rope_joint is None and rope_txt is not None and not torch.is_grad_enabled():
            rope_joint = torch.cat([rope_txt, rope_img])

        attn_out = None
        image_q_only = False
        if (
            self.qkv is None
            and rope_joint is not None
            and not torch.is_grad_enabled()
            and h.device.type == "mps"
            and h.dtype == torch.bfloat16
        ):
            if not self.text_out:
                q_in = h[:, n_txt:]
                q_raw = self.q_proj(q_in)
                q = qk_norm_rope_operand(
                    q_raw,
                    self.q_norm,
                    rope_joint,
                    self.num_heads,
                    self.head_dim,
                    cis_offset=n_txt,
                    inplace=True,
                )
                image_q_only = q is not None
            else:
                q_raw = self.q_proj(h)
                q = qk_norm_rope_operand(
                    q_raw, self.q_norm, rope_joint, self.num_heads, self.head_dim, inplace=True
                )
            if q is not None:
                k_raw = self.k_proj(h)
                k = qk_norm_rope_operand(
                    k_raw, self.k_norm, rope_joint, self.num_kv_heads, self.head_dim, inplace=True
                )
                if k is not None:
                    v = self.v_proj(h).view(batch, n_tokens, self.num_kv_heads, self.head_dim)
                    attn_out = scaled_dot_product(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        backend=self.backend,
                        enable_gqa=self.num_kv_heads != self.num_heads,
                    )

        if attn_out is None:
            if self.qkv is not None:
                q, k, v = self.qkv(h).reshape(batch, n_tokens, 3, self.num_heads, self.head_dim).unbind(2)
            else:
                q = self.q_proj(h).reshape(batch, n_tokens, self.num_heads, self.head_dim)
                k = self.k_proj(h).reshape(batch, n_tokens, self.num_kv_heads, self.head_dim)
                v = self.v_proj(h).reshape(batch, n_tokens, self.num_kv_heads, self.head_dim)
            q, k = self.q_norm(q), self.k_norm(k)
            if rope_joint is not None:
                q, k = apply_rope(q, k, rope_joint)  # one pass, same values
            else:
                qx, kx = apply_rope(q[:, n_txt:], k[:, n_txt:], rope_img)
                qy, ky = q[:, :n_txt], k[:, :n_txt]
                if rope_txt is not None:
                    qy, ky = apply_rope(qy, ky, rope_txt)
                q, k = torch.cat([qy, qx], dim=1), torch.cat([ky, kx], dim=1)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            attn_out = scaled_dot_product(
                q,
                k,
                v,
                backend=self.backend,
                enable_gqa=self.num_kv_heads != self.num_heads,
            )

        token_offset = 0
        if not self.text_out:
            # text still supplied keys and values to the attention above; from
            # here on only the image rows are computed
            h = h[:, n_txt:]
            tokens = tokens[:, n_txt:] if batch == 1 else tokens[:, n_txt:].contiguous()
            if not image_q_only:
                token_offset = n_txt

        if self.attn_gate is not None:
            gate_logits = self.attn_gate(h)
            attn = gated_attn_transpose_(gate_logits, attn_out, token_offset=token_offset)
            if attn is None:
                n_out = h.shape[1]
                attn = (
                    attn_out[:, :, token_offset : token_offset + n_out]
                    .transpose(1, 2)
                    .reshape(batch, n_out, dim)
                )
                attn = attn * torch.sigmoid(gate_logits)
        else:
            n_out = h.shape[1]
            attn = (
                attn_out[:, :, token_offset : token_offset + n_out].transpose(1, 2).reshape(batch, n_out, dim)
            )

        tokens = gated_norm_residual(tokens, g1, self.attn_post_norm, self.attn_proj(attn), inplace=inplace)
        mlp = self.mlp(norm_modulate_operand(self.norm2, tokens, s2, c2, operand=autocast_operand))
        return gated_norm_residual(tokens, g2, self.mlp_post_norm, mlp, inplace=not torch.is_grad_enabled())
