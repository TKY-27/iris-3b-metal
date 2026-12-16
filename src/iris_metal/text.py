"""Prompt encoding with the Qwen3-VL language stack, one decoder layer at a time.

Produces the same states as the upstream ``Qwen3VLTextEncoder`` (selected
hidden layers over the caption and template suffix, zero-padded to
``max_length``) without holding the 8 GB model:

- the template is right-padded and attention is causal, so real tokens never
  see the padding; only the real tokens are run;
- layers past the deepest selected hidden layer, the final norm and the vision
  tower are never loaded;
- each layer's weights are read from the safetensors shards, used for every
  prompt, and staged in three alternating shared slots on MPS.

The arithmetic follows the transformers implementation in BF16: FP32
RMSNorm statistics, BF16 linears, residuals and rotary products.
"""

import json
import logging
import sys
import types
from collections import deque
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
from iris_metal import kernels as _kernels
from iris_metal.cache import QWEN_FILES, QWEN_REPO, QWEN_REVISION, cached_snapshot
from iris_metal.kernels import silu_mul_
from iris_metal.loading import (
    TensorInfo,
    _rdadvise,
    _shared_mps_host_view,
    read_header,
    read_into,
)

logger = logging.getLogger(__name__)

VALIDATED_REVISIONS = {QWEN_REPO: QWEN_REVISION}
_PREFIX = "model.language_model."
_ORIG_TENSOR_COPY = torch.Tensor.copy_
_STREAM_SLOTS = 3
_READ_WORKERS = 4
_PARALLEL_SPAN_BYTES = 4 << 20


class _FastTokenizer:
    """Direct ``tokenizers.Tokenizer`` adapter matching the subset of ``AutoTokenizer``
    used by ``StreamingQwen3VLEncoder`` without importing ``transformers``."""

    def __init__(self, inner, pad_token_id: int | None = None):
        self._inner = inner
        self.pad_token_id = pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._inner.encode(text, add_special_tokens=add_special_tokens).ids

    def __call__(self, texts: str | list[str], add_special_tokens: bool = True) -> dict[str, list]:
        if isinstance(texts, str):
            return {"input_ids": self._inner.encode(texts, add_special_tokens=add_special_tokens).ids}
        return {
            "input_ids": [
                enc.ids for enc in self._inner.encode_batch(texts, add_special_tokens=add_special_tokens)
            ]
        }


def _transformers_tokenizer_patched() -> bool:
    mod = sys.modules.get("transformers")
    if mod is None:
        return False
    if not isinstance(mod, types.ModuleType):
        return True
    if "AutoTokenizer" not in mod.__dict__:
        return False
    auto = mod.__dict__["AutoTokenizer"]
    if auto is None:
        return True
    fp = getattr(auto, "from_pretrained", None)
    func = getattr(fp, "__func__", fp)
    module_name = getattr(func, "__module__", "") or ""
    return not module_name.startswith("transformers.")


def _load_tokenizer(root: Path):
    tokenizer_json = root / "tokenizer.json"
    if tokenizer_json.is_file() and not _transformers_tokenizer_patched():
        try:
            pad_token: str | None = None
            cfg_path = root / "tokenizer_config.json"
            if cfg_path.is_file():
                tc = json.loads(cfg_path.read_text())
                if tc.get("split_special_tokens"):
                    raise ValueError("split_special_tokens requires AutoTokenizer")
                pad = tc.get("pad_token")
                if isinstance(pad, dict):
                    pad = pad.get("content")
                if isinstance(pad, str):
                    pad_token = pad
            from tokenizers import Tokenizer

            inner = Tokenizer.from_file(str(tokenizer_json))
            inner.no_padding()
            inner.no_truncation()
            pad_token_id = inner.token_to_id(pad_token) if pad_token is not None else None
            return _FastTokenizer(inner, pad_token_id=pad_token_id)
        except Exception:
            pass
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(root)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    fn = getattr(_kernels, "qwen_rms_norm", None)
    if (
        fn is not None
        and x.device.type == "mps"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        return fn(x, weight, eps)
    x32 = x.float()
    return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _residual_rms_norm(
    h: torch.Tensor, branch: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    fn = getattr(_kernels, "qwen_residual_rms_norm_", None)
    if (
        fn is not None
        and h.device.type == "mps"
        and h.dtype == torch.bfloat16
        and branch.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        x = fn(h, branch, weight, eps)
        return h, x
    h = h + branch
    return h, rms_norm(h, weight, eps)


def _swap_halves(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((second, first), dim=-1)


def _qk_norm_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    fn = getattr(_kernels, "qwen_qk_norm_rope_", None)
    if (
        fn is not None
        and q.device.type == "mps"
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and qw.dtype == torch.bfloat16
        and kw.dtype == torch.bfloat16
    ):
        q, k = fn(q, k, qw, kw, cos, sin, eps)
        return q.transpose(1, 2), k.transpose(1, 2)
    q = rms_norm(q, qw, eps).transpose(1, 2)
    k = rms_norm(k, kw, eps).transpose(1, 2)
    return q * cos + _swap_halves(q) * sin, k * cos + _swap_halves(k) * sin


def _swiglu_mlp(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    fn = getattr(_kernels, "swiglu_up_nax", None)
    if fn is not None:
        return fn(x, w_gate, w_up)
    return silu_mul_(F.linear(x, w_gate), F.linear(x, w_up))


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
        self._prefix_kv_storage: torch.Tensor | None = None

        self.tokenizer = _load_tokenizer(root)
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
        embedding = paths[name], headers[paths[name]][name]
        layers = [_plan_layer(index, paths, headers) for index in range(self.hidden_layers[-1])]
        self._embedding = embedding
        self._layers = layers

    def _advise(self, index: int) -> None:
        if index < len(self._layers):
            for span in self._layers[index].spans:
                _rdadvise(
                    self._readers[span.path].fileno(),
                    span.offset,
                    (span.end - span.start) * span.dtype.itemsize,
                )

    @torch.inference_mode()
    def _read_span_slice(self, host: torch.Tensor, span: _Span, start: int, end: int) -> None:
        dest = host[start:end]
        offset = span.offset + (start - span.start) * span.dtype.itemsize
        # The official BF16 shards read directly into the upload/shared slot.
        source = dest if span.dtype == self.dtype else torch.empty_like(dest, dtype=span.dtype)
        read_into(self._readers[span.path].fileno(), offset, source)
        if source is not dest:
            dest.copy_(source)

    @torch.inference_mode()
    def _read_layer(self, index: int) -> None:
        host = self._sources[index % len(self._sources)]
        for span in self._layers[index].spans:
            self._read_span_slice(host, span, span.start, span.end)

    def _submit_layer_read(self, pool: ThreadPoolExecutor, index: int) -> list:
        host = self._sources[index % len(self._sources)]
        futures = []
        for span in self._layers[index].spans:
            total = span.end - span.start
            if total * span.dtype.itemsize >= _PARALLEL_SPAN_BYTES:
                chunk = ((total + _READ_WORKERS - 1) // _READ_WORKERS + 4095) & ~4095
                pos = span.start
                while pos < span.end:
                    end = min(pos + chunk, span.end)
                    futures.append(pool.submit(self._read_span_slice, host, span, pos, end))
                    pos = end
            else:
                futures.append(pool.submit(self._read_span_slice, host, span, span.start, span.end))
        return futures

    def _weights(self, index: int, *, zero_copy: bool = False) -> dict[str, torch.Tensor]:
        layer = self._layers[index]
        slot = index % len(self._sources)
        if zero_copy:
            data = self._buffers[slot][: layer.size]
        else:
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
        q, k = _qk_norm_rope_pair(
            F.linear(x, w["q_proj"]).view(batch, length, self.heads, self.head_dim),
            F.linear(x, w["k_proj"]).view(batch, length, self.kv_heads, self.head_dim),
            w["q_norm"],
            w["k_norm"],
            cos,
            sin,
            self.eps,
        )
        v = F.linear(x, w["v_proj"]).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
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
        h, x = _residual_rms_norm(
            h,
            F.linear(attn.transpose(1, 2).reshape(batch, length, -1), w["o_proj"]),
            w["post_attention_layernorm"],
            self.eps,
        )
        h = h + F.linear(_swiglu_mlp(x, w["gate_proj"], w["up_proj"]), w["down_proj"])
        return h, (k, v)

    def encode(self, texts: list[str], raise_if_cancelled: Callable[[], None] | None = None) -> TextEncoding:
        """``[B, max_length, layers, dim]`` states and ``[B, max_length]`` mask for ``texts``.
        ``raise_if_cancelled`` runs before each layer is processed."""
        try:
            return self._encode(texts, raise_if_cancelled)
        finally:
            try:
                had_mps_buffers = bool(self._buffers) and self.device.type == "mps"
                if had_mps_buffers:
                    # Also covers exceptions before the layer's completion event.
                    torch.mps.synchronize()
            finally:
                self._sources.clear()
                self._buffers.clear()
                try:
                    if had_mps_buffers:
                        torch.mps.empty_cache()
                finally:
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

        zero_copy = (
            mps and torch.Tensor.copy_ is _ORIG_TENSOR_COPY and hasattr(torch.mps, "_host_alias_storage")
        )
        if zero_copy:
            # Ensure recycled pooled MTLBuffers are idle before CPU threads write into them.
            torch.mps.synchronize()
            slots = min(_STREAM_SLOTS, depth)
            views = [_shared_mps_host_view((size,), self.dtype, self.device) for _ in range(slots)]
            if all(v is not None for v in views):
                self._buffers = [m for m, _ in views]
                self._sources = [c for _, c in views]
            else:
                zero_copy = False
            views.clear()
        if not zero_copy:
            self._sources = [
                torch.empty(size, dtype=self.dtype, device="cpu") for _ in range(2 if mps else 1)
            ]
            if mps:
                self._buffers = [torch.empty_like(host, device=self.device) for host in self._sources]

        if mps:
            slots = len(self._buffers)
            events = [torch.mps.Event() for _ in range(slots)]
            for k in range(min(slots, depth)):
                self._advise(k)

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

        prefix_kv_dev = None
        if self._prefix_kv and self._prefix_kv_storage is not None and len(self._prefix_kv) == depth:
            prefix_kv_dev = self._prefix_kv_storage.to(self.device, non_blocking=mps)
        cache_dev = (
            torch.empty((depth, 2, 1, self.kv_heads, p, self.head_dim), dtype=self.dtype, device=self.device)
            if cold
            else None
        )
        captured: list[list[torch.Tensor]] = [[] for _ in texts]

        def run_layer(index: int, weights: dict[str, torch.Tensor], prefix_dev: torch.Tensor | None) -> None:
            prefix = None
            if prefix_dev is not None:
                prefix = (prefix_dev[index, 0], prefix_dev[index, 1])
            elif self._prefix_kv:
                key, value = self._prefix_kv[index]
                prefix = key.to(self.device, non_blocking=mps), value.to(self.device, non_blocking=mps)
            for i, (cos, sin) in enumerate(ropes):
                states[i], kv = self._layer(states[i], cos, sin, weights, prefix, masks[i])
                if cold and i == 0:
                    assert cache_dev is not None
                    prefix = (kv[0][:, :, :p], kv[1][:, :, :p])
                    cache_dev[index, 0].copy_(prefix[0])
                    cache_dev[index, 1].copy_(prefix[1])
                if index + 1 in self.hidden_layers:
                    # Clone so optional in-place residual kernels on later layers cannot alias.
                    captured[i].append(states[i][0, p - starts[i] :].clone())

        pool = ThreadPoolExecutor(max_workers=_READ_WORKERS if zero_copy else 1) if mps else None
        try:
            if zero_copy:
                assert pool is not None
                pending_ring: deque[list] = deque()
                pending_ring.append(self._submit_layer_read(pool, 0))
                if depth > 1:
                    pending_ring.append(self._submit_layer_read(pool, 1))
                for index in range(depth):
                    if raise_if_cancelled is not None:
                        raise_if_cancelled()
                    for future in pending_ring.popleft():
                        future.result()
                    weights = self._weights(index, zero_copy=True)
                    run_layer(index, weights, prefix_kv_dev)
                    events[index % slots].record()
                    del weights
                    next_idx = index + 2
                    if next_idx < depth:
                        self._advise(next_idx + 1)
                        if next_idx >= slots:
                            events[next_idx % slots].synchronize()
                        pending_ring.append(self._submit_layer_read(pool, next_idx))
                for event in events:
                    event.synchronize()
            else:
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
                    run_layer(index, weights, prefix_kv_dev)
                    if mps:
                        events[index % 2].record()
                    del weights
                if mps:
                    for event in events[:depth]:
                        event.synchronize()
            if cold:
                assert cache_dev is not None
                cpu_buf = cache_dev.cpu()
                del cache_dev
                self._prefix_kv_storage = cpu_buf
                self._prefix_kv = [(cpu_buf[i, 0], cpu_buf[i, 1]) for i in range(depth)]
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            prefix_kv_dev = None

        length = self.cfg.max_length
        embeddings = torch.zeros(len(texts), length, len(self.hidden_layers), self.cfg.dim, dtype=self.dtype)
        mask = torch.zeros(len(texts), length, dtype=torch.int64)
        for i, layers in enumerate(captured):
            stacked = torch.stack(layers, dim=1).cpu()
            embeddings[i, : stacked.shape[0]] = stacked
            mask[i, : stacked.shape[0]] = 1
        return TextEncoding(embeddings=embeddings, mask=mask)
