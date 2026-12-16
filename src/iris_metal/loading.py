"""Load a released Iris-3B checkpoint directory for Apple GPU inference."""

import contextlib
import json
import math
import os
import struct
import sys
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch
from omegaconf import OmegaConf
from torch import nn

from iris3b.config import Config, inference_config
from iris3b.models.dit import IrisDiT

_PREFETCH_TENSORS = 8
_STAGING_BYTES = 256 << 20


class TensorInfo(NamedTuple):
    offset: int  # absolute file offset
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in safetensors header")
    return fields


def read_header(file: BinaryIO) -> dict[str, TensorInfo]:
    """Read and validate a little-endian safetensors file without mapping its data."""
    size = os.fstat(file.fileno()).st_size
    length = int.from_bytes(file.read(8), "little")
    if not 0 < length <= min(64 << 20, size - 8):
        raise ValueError("invalid safetensors header length")
    header = json.loads(file.read(length).decode("utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    header.pop("__metadata__", None)
    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    base = 8 + length
    tensors = {}
    for name, entry in header.items():
        try:
            dtype = dtypes[entry["dtype"]]
            shape = entry["shape"]
            start, end = entry["data_offsets"]
            if (
                not isinstance(shape, list)
                or any(type(d) is not int or d < 0 for d in shape)
                or type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end <= size - base
                or end - start != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid safetensors entry {name!r}") from exc
        tensors[name] = TensorInfo(base + start, tuple(shape), dtype)
    cursor = base
    for info in sorted(tensors.values(), key=lambda t: (t.offset, t.numel)):
        if info.offset != cursor:
            raise ValueError("overlapping or non-contiguous safetensors data")
        cursor += info.numel * info.dtype.itemsize
    if cursor != size:
        raise ValueError("incomplete safetensors header")
    return tensors


def _rdadvise(fd: int, offset: int, length: int) -> None:
    if sys.platform == "darwin" and length > 0:
        import fcntl

        with contextlib.suppress(OSError):  # advisory only
            fcntl.fcntl(fd, 44, struct.pack("qi", offset, min(length, 2**31 - 1)))


def read_into(fd: int, offset: int, tensor: torch.Tensor) -> None:
    """Fill a contiguous CPU tensor, including on short positional reads."""
    data = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
    while data:
        count = os.preadv(fd, [data], offset)
        if not count:
            raise OSError("unexpected end of safetensors file")
        offset += count
        data = data[count:]


def load_config(checkpoint: str | Path, overrides: list[str] | None = None) -> Config:
    path = Path(checkpoint) / "config.yaml"
    return inference_config(OmegaConf.to_container(OmegaConf.load(path)), overrides)


def linear_dtypes(model: nn.Module, trunk: torch.dtype) -> dict[str, torch.dtype]:
    """Storage dtype of every linear weight and bias.

    The patch transformer uses ``trunk``. The text adapter and the pixel stage
    stay BF16 whenever the trunk is reduced precision: the pixel stream
    reaches about 1.4e4, too close to FP16's 6.5e4 limit, and neither part is
    sensitive to BF16 rounding.
    """
    side = torch.float32 if trunk == torch.float32 else torch.bfloat16  # text adapter and pixel stage
    side_modules = set()
    for dit in (module for module in model.modules() if isinstance(module, IrisDiT)):
        for part in (dit.y_embedder, dit.pixel_embedder, dit.pixel_blocks, dit.final_layer):
            side_modules.update(id(sub) for sub in part.modules())
    return {
        (f"{name}.{param}" if name else param): side if id(module) in side_modules else trunk
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        for param, _ in module.named_parameters(recurse=False)
    }


def load_weights(
    model: nn.Module,
    path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    raise_if_cancelled: Callable[[], None] | None = None,
) -> nn.Module:
    """Stream a safetensors file into ``model``, built on the meta device.

    Linear weights and biases are stored as ``linear_dtypes(model, dtype)``
    says; everything else (norm gains, adaLN biases, position tables) stays
    FP32. Cast on CPU before upload. On MPS, bound lookahead by both tensor
    count and combined input and converted bytes (a single larger tensor is staged alone).
    Cancellation and device operations stay on the calling thread.
    """
    linear = linear_dtypes(model, dtype)
    state = {}
    with open(path, "rb") as file:
        header = read_header(file)
        keys = sorted(header, key=lambda key: header[key].offset)
        fd = file.fileno()

        def read(key: str) -> torch.Tensor:
            info = header[key]
            tensor = torch.empty(info.shape, dtype=info.dtype, device="cpu")
            read_into(fd, info.offset, tensor)
            target = linear.get(key, torch.float32)
            return tensor if tensor.dtype == target else tensor.to(target)

        if device.type != "mps":
            for key in keys:
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
                state[key] = read(key).to(device)
        else:
            pending = deque()
            staged = 0
            index = 0
            pool = ThreadPoolExecutor(max_workers=4)
            try:
                for key in keys:
                    if raise_if_cancelled is not None:
                        raise_if_cancelled()
                    while index < len(keys) and len(pending) < _PREFETCH_TENSORS:
                        name = keys[index]
                        info = header[name]
                        target = linear.get(name, torch.float32)
                        size = info.numel * (
                            target.itemsize + (info.dtype.itemsize if info.dtype != target else 0)
                        )
                        if pending and staged + size > _STAGING_BYTES:
                            break
                        _rdadvise(fd, info.offset, info.numel * info.dtype.itemsize)
                        pending.append((pool.submit(read, name), size))
                        staged += size
                        index += 1
                    future, size = pending.popleft()
                    state[key] = future.result().to(device)
                    staged -= size
                    del future
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
            except BaseException:
                # A retained cancellation traceback must not pin a partial model.
                state.clear()
                raise
            finally:
                pool.shutdown(cancel_futures=True)
                pending.clear()
    model.load_state_dict(state, strict=True, assign=True)
    del state
    return model.eval().requires_grad_(False)


def load_dit(
    checkpoint: str | Path,
    cfg: Config,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    raise_if_cancelled: Callable[[], None] | None = None,
) -> IrisDiT:
    """The text-to-image model of a released checkpoint directory."""
    with torch.device("meta"):
        model = IrisDiT(cfg.model)
    return load_weights(model, Path(checkpoint) / "model.safetensors", device, dtype, raise_if_cancelled)
