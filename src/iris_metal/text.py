"""Prompt encoding with the Qwen3-VL language stack, one decoder layer at a time.

Produces the same states as the upstream ``Qwen3VLTextEncoder`` (selected
hidden layers over the caption and template suffix, zero-padded to
``max_length``) without holding the 8 GB model:

- the template is right-padded and attention is causal, so real tokens never
  see the padding; only the real tokens are run;
- layers past the deepest selected hidden layer, the final norm and the vision
  tower are never loaded;
- each layer's weights are read from the safetensors shards, used for every
  prompt, and staged in two alternating slots on MPS.

The arithmetic follows the transformers implementation in BF16: FP32
RMSNorm statistics, BF16 linears, residuals and rotary products.
"""

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from iris3b.config import TextEncoderConfig
from iris3b.text.base import TextEncoding
from iris3b.text.qwen3_vl import _PROMPT_PREFIX, _PROMPT_SUFFIX
from iris_metal.cache import QWEN_FILES, QWEN_REPO, QWEN_REVISION, cached_snapshot
from iris_metal.kernels import silu_mul_
from iris_metal.loading import TensorInfo, _rdadvise, read_header, read_into

logger = logging.getLogger(__name__)

VALIDATED_REVISIONS = {QWEN_REPO: QWEN_REVISION}
_PREFIX = "model.language_model."


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _swap_halves(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((second, first), dim=-1)


_PARTS = {
    "input_layernorm": "input_layernorm",
    "post_attention_layernorm": "post_attention_layernorm",
    **{p: f"self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")},
    **{p: f"mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")},
}


class _Span(NamedTuple):
    path: Path
    offset: int
    dtype: torch.dtype
    start: int
    end: int


class _Layer(NamedTuple):
    spans: list[_Span]
    views: dict[str, tuple[int, TensorInfo]]
    size: int


def _plan_layer(index, paths, headers) -> _Layer:
    parts = []
    for key, part in _PARTS.items():
        name = f"{_PREFIX}layers.{index}.{part}.weight"
        path = paths[name]
        parts.append((path, headers[path][name], key))
    spans = []
    views = {}
    size = 0
    for path, info, key in sorted(parts, key=lambda item: (item[0], item[1].offset)):
        views[key] = (size, info)
        end = size + info.numel
        prev = spans[-1] if spans else None
        if (
            prev
            and path == prev.path
            and info.dtype == prev.dtype
            and info.offset == prev.offset + (size - prev.start) * prev.dtype.itemsize
        ):
            spans[-1] = prev._replace(end=end)
        else:
            spans.append(_Span(path, info.offset, info.dtype, size, end))
        size = end
    return _Layer(spans, views, size)


class StreamingQwen3VLEncoder:
    def __init__(self, cfg: TextEncoderConfig, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.hidden_layers = tuple(cfg.hidden_layers)
        if cfg.on_caption_overflow not in ("warn", "error", "silent"):
            raise ValueError(f"unknown text_encoder.on_caption_overflow {cfg.on_caption_overflow!r}")
        root = Path(cfg.pretrained)
        if not root.is_dir():
            revision = VALIDATED_REVISIONS.get(cfg.pretrained)
            root = cached_snapshot(cfg.pretrained, revision, language=True)
            if root is None:
                root = Path(snapshot_download(cfg.pretrained, revision=revision, allow_patterns=QWEN_FILES))
        config = json.loads((root / "config.json").read_text())["text_config"]
        if config["hidden_size"] != cfg.dim:
            raise ValueError(f"text encoder width {config['hidden_size']} != text_encoder.dim {cfg.dim}")
        # the deepest hidden state transformers reports is normed; only earlier layers are raw
        last = config["num_hidden_layers"] - 1
        if not self.hidden_layers or list(self.hidden_layers) != sorted(set(self.hidden_layers)):
            raise ValueError("text_encoder.hidden_layers must be sorted, unique and non-empty")
        if self.hidden_layers[0] < 1 or self.hidden_layers[-1] > last:
            raise ValueError(f"text_encoder.hidden_layers must lie in [1, {last}]")
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        self.eps = config["rms_norm_eps"]
        theta = config.get("rope_theta") or config["rope_parameters"]["rope_theta"]
        self.inv_freq = 1.0 / theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)

        weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        if (
            not isinstance(weight_map, dict)
            or not weight_map
            or any(
                not isinstance(shard, str)
                or not shard
                or shard in (".", "..")
                or shard != Path(shard).name
                or "\\" in shard
                for shard in weight_map.values()
            )
        ):
            raise ValueError("text encoder index must name flat shard files within its snapshot")
        self._weight_map = {key: root / shard for key, shard in weight_map.items()}
        self._embedding: tuple[Path, TensorInfo] | None = None
        self._layers: list[_Layer] = []
        self._readers: dict[Path, BinaryIO] = {}
        self._sources: list[torch.Tensor] = []
        self._buffers: list[torch.Tensor] = []
        self._prefix_kv: list[tuple[torch.Tensor, torch.Tensor]] = []

        self.tokenizer = AutoTokenizer.from_pretrained(root)
        self._prefix = self.tokenizer.encode(_PROMPT_PREFIX, add_special_tokens=False)
        self._suffix = self.tokenizer.encode(_PROMPT_SUFFIX, add_special_tokens=False)
        self.caption_budget = cfg.max_length - len(self._suffix)
        if self.caption_budget < 1:
            raise ValueError(f"text_encoder.max_length={cfg.max_length} leaves no room for a caption")

    def _ensure_plan(self) -> None:
        if self._embedding is not None:
            return
        paths = {key: path for key, path in self._weight_map.items() if key.startswith(_PREFIX)}
        headers = {}
        for path in set(paths.values()):
            with path.open("rb") as file:
                headers[path] = read_header(file)
        name = _PREFIX + "embed_tokens.weight"
        self._embedding = paths[name], headers[paths[name]][name]
        self._layers = [_plan_layer(index, paths, headers) for index in range(self.hidden_layers[-1])]

    def _advise(self, index: int) -> None:
        if index < len(self._layers):
            for span in self._layers[index].spans:
                _rdadvise(
                    self._readers[span.path].fileno(),
                    span.offset,
                    (span.end - span.start) * span.dtype.itemsize,
                )

    @torch.inference_mode()
    def _read_layer(self, index: int) -> None:
        host = self._sources[index % len(self._sources)]
        for span in self._layers[index].spans:
            dest = host[span.start : span.end]
            # The official BF16 shards read directly into the upload slot.
            source = dest if span.dtype == self.dtype else torch.empty_like(dest, dtype=span.dtype)
            read_into(self._readers[span.path].fileno(), span.offset, source)
            if source is not dest:
                dest.copy_(source)

    def _weights(self, index: int) -> dict[str, torch.Tensor]:
        layer = self._layers[index]
        slot = index % len(self._sources)
        data = self._sources[slot][: layer.size]
        if self._buffers:
            data = self._buffers[slot][: layer.size].copy_(data, non_blocking=True)
        return {
            key: data[start : start + info.numel].view(info.shape)
            for key, (start, info) in layer.views.items()
        }

    def _token_ids(self, texts: list[str]) -> list[list[int]]:
        captions = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        longest = max(len(ids) for ids in captions)
        if longest > self.caption_budget:
            message = f"prompt is {longest} tokens; only the first {self.caption_budget} are used"
            if self.cfg.on_caption_overflow == "error":
                raise ValueError(message)
            if self.cfg.on_caption_overflow == "warn":
                logger.warning(message)
        return [self._prefix + ids[: self.caption_budget] + self._suffix for ids in captions]

    def _embed(self, ids: list[int]) -> torch.Tensor:
        """Reads only the embedding rows in use, not the 0.8 GB table."""
        path, info = self._embedding
        vocab, width = info.shape
        rows = {}
        for token in dict.fromkeys(ids):
            if not 0 <= token < vocab:
                raise ValueError("token outside embedding vocabulary")
            row = torch.empty(width, dtype=info.dtype, device="cpu")
            read_into(self._readers[path].fileno(), info.offset + token * row.nbytes, row)
            rows[token] = row
        return torch.stack([rows[i] for i in ids]).to(self.device, self.dtype)[None]

    def _rope(self, length: int, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.arange(start, start + length).float()[:, None] * self.inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        # Fold rotate_half's sign into the shared sine table once. Keep
        # both rotary products separate so each still rounds to BF16.
        sin = angles.sin()
        sin[:, : self.head_dim // 2].neg_()
        return angles.cos().to(self.device, self.dtype), sin.to(self.device, self.dtype)

    def _layer(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, w: dict, prefix, mask):
        batch, length, _ = h.shape
        x = rms_norm(h, w["input_layernorm"], self.eps)
        q = F.linear(x, w["q_proj"]).view(batch, length, self.heads, self.head_dim)
        k = F.linear(x, w["k_proj"]).view(batch, length, self.kv_heads, self.head_dim)
        v = F.linear(x, w["v_proj"]).view(batch, length, self.kv_heads, self.head_dim)
        q = rms_norm(q, w["q_norm"], self.eps).transpose(1, 2)
        k = rms_norm(k, w["k_norm"], self.eps).transpose(1, 2)
        q = q * cos + _swap_halves(q) * sin
        k = k * cos + _swap_halves(k) * sin
        v = v.transpose(1, 2)
        if prefix is not None:
            k = torch.cat((prefix[0], k), dim=2)
            v = torch.cat((prefix[1], v), dim=2)
        if prefix is not None and mask is None:
            # On MPS, short queries select a differently rounded kernel.
            # Pad only Q to preserve the original square causal SDPA.
            q = F.pad(q, (0, 0, k.size(2) - length, 0))
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)[:, :, -length:]
        else:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=True
            )
        h = h + F.linear(attn.transpose(1, 2).reshape(batch, length, -1), w["o_proj"])
        x = rms_norm(h, w["post_attention_layernorm"], self.eps)
        h = h + F.linear(silu_mul_(F.linear(x, w["gate_proj"]), F.linear(x, w["up_proj"])), w["down_proj"])
        return h, (k, v)

    def encode(self, texts: list[str], raise_if_cancelled: Callable[[], None] | None = None) -> TextEncoding:
        """``[B, max_length, layers, dim]`` states and ``[B, max_length]`` mask for ``texts``.
        ``raise_if_cancelled`` runs before each layer is processed."""
        try:
            return self._encode(texts, raise_if_cancelled)
        finally:
            try:
                if self._buffers:
                    # Also covers exceptions before the layer's completion event.
                    torch.mps.synchronize()
            finally:
                self._sources.clear()
                self._buffers.clear()
                for reader in self._readers.values():
                    reader.close()
                self._readers.clear()

    @torch.no_grad()
    def _encode(self, texts: list[str], raise_if_cancelled: Callable[[], None] | None) -> TextEncoding:
        self._ensure_plan()
        assert self._embedding is not None
        sequences = self._token_ids(texts)
        paths = {span.path for layer in self._layers for span in layer.spans}
        paths.add(self._embedding[0])
        for path in paths:
            self._readers[path] = path.open("rb")
        depth = len(self._layers)
        mps = self.device.type == "mps"
        size = max(layer.size for layer in self._layers)
        self._sources = [torch.empty(size, dtype=self.dtype, device="cpu") for _ in range(2 if mps else 1)]
        if mps:
            self._buffers = [torch.empty_like(host, device=self.device) for host in self._sources]
            events = [torch.mps.Event(), torch.mps.Event()]
            self._advise(0)
            self._advise(1)

        # Extract the causal prefix once from the first prompt. Publish only
        # a complete cache, so cancellation cannot leave a partial prefix.
        p = len(self._prefix)
        # MPS SDPA for narrow heads can depend on future tokens even
        # with is_causal=True. Only reuse KV for Qwen's validated head size.
        reusable = p > 0 and (not mps or self.head_dim == 128)
        cold = reusable and not self._prefix_kv
        starts = [p if reusable and (not cold or i > 0) else 0 for i in range(len(texts))]
        states, ropes, masks = [], [], []
        for ids, start in zip(sequences, starts, strict=True):
            length = len(ids) - start
            states.append(self._embed(ids[start:]))
            ropes.append(self._rope(length, start))
            mask = None
            if start and not (mps and length <= 8):
                mask = torch.ones((length, len(ids)), dtype=torch.bool, device=self.device).tril(
                    diagonal=start
                )
            masks.append(mask)
        captured: list[list[torch.Tensor]] = [[] for _ in texts]
        cache = []
        pool = ThreadPoolExecutor(max_workers=1) if mps else None
        try:
            pending = None
            for index in range(depth):
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
                if pool is None:
                    self._read_layer(index)
                else:
                    self._advise(index + 2)
                    if index == 0:
                        pending = pool.submit(self._read_layer, 0)
                    pending.result()
                    if index + 1 < depth:
                        # Wait before the worker overwrites a host slot as well
                        # as before the GPU reuses the corresponding device slot.
                        if index:
                            events[(index + 1) % 2].synchronize()
                        pending = pool.submit(self._read_layer, index + 1)
                weights = self._weights(index)
                prefix = None
                if self._prefix_kv:
                    key, value = self._prefix_kv[index]
                    prefix = key.to(self.device, non_blocking=mps), value.to(self.device, non_blocking=mps)
                for i, (cos, sin) in enumerate(ropes):
                    states[i], kv = self._layer(states[i], cos, sin, weights, prefix, masks[i])
                    if cold and i == 0:
                        prefix = (kv[0][:, :, :p], kv[1][:, :, :p])
                        cache.append(tuple(t.to("cpu", copy=True, non_blocking=mps) for t in prefix))
                    if index + 1 in self.hidden_layers:
                        captured[i].append(states[i][0, p - starts[i] :])
                if mps:
                    events[index % 2].record()
                del weights
            if mps:
                for event in events[:depth]:
                    event.synchronize()
                self._buffers.clear()
            if cold:
                self._prefix_kv = cache
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)

        length = self.cfg.max_length
        embeddings = torch.zeros(len(texts), length, len(self.hidden_layers), self.cfg.dim, dtype=self.dtype)
        mask = torch.zeros(len(texts), length, dtype=torch.int64)
        for i, layers in enumerate(captured):
            stacked = torch.stack(layers, dim=1).cpu()
            embeddings[i, : stacked.shape[0]] = stacked
            mask[i, : stacked.shape[0]] = 1
        return TextEncoding(embeddings=embeddings, mask=mask)
