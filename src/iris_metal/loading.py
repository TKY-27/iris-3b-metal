"""Load a released Iris-3B checkpoint directory for Apple GPU inference."""

import contextlib
import json
import math
import os
import struct
import sys
import threading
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
_ORIG_TENSOR_TO = torch.Tensor.to
_META_LOCK = threading.RLock()


@contextlib.contextmanager
def _fast_meta_init():
    """Skip initializers immediately overwritten by assign=True, only on this thread."""
    with _META_LOCK:
        # DeviceContext caches the original factory functions on its first dispatch.
        with torch.device("meta"):
            torch.empty(0)
        owner = threading.get_ident()
        linear, conv = nn.Linear.reset_parameters, nn.Conv2d.reset_parameters
        initialize, randn = IrisDiT.initialize_weights, torch.randn

        def reset_linear(module):
            if threading.get_ident() != owner or not module.weight.is_meta:
                return linear(module)

        def reset_conv(module):
            if threading.get_ident() != owner or not module.weight.is_meta:
                return conv(module)

        def initialize_weights(module):
            if threading.get_ident() != owner or not module.s_embedder.proj.weight.is_meta:
                return initialize(module)

        def random_normal(*size, **kw):
            if threading.get_ident() == owner and torch.empty(0, device=kw.get("device")).is_meta:
                kw.pop("generator", None)
                return torch.empty(*size, **kw)
            return randn(*size, **kw)

        try:
            nn.Linear.reset_parameters = reset_linear
            nn.Conv2d.reset_parameters = reset_conv
            IrisDiT.initialize_weights = initialize_weights
            torch.randn = random_normal
            yield
        finally:
            nn.Linear.reset_parameters = linear
            nn.Conv2d.reset_parameters = conv
            IrisDiT.initialize_weights = initialize
            torch.randn = randn


def _nocache(fd: int) -> None:
    # One-shot weights should not displace the repeatedly streamed Qwen shards.
    if sys.platform == "darwin":
        import fcntl

        with contextlib.suppress(OSError):
            fcntl.fcntl(fd, 48, 1)  # F_NOCACHE


def _shared_mps_host_view(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Allocate an MPS tensor and return ``(mps_tensor, cpu_alias)`` backed by the same
    ``MTLStorageModeShared`` buffer, or ``None`` if host aliasing is unavailable."""
    if device.type != "mps" or not hasattr(torch.mps, "_host_alias_storage"):
        return None
    if math.prod(shape) == 0:
        return torch.empty(shape, dtype=dtype, device=device), torch.empty(shape, dtype=dtype, device="cpu")
    try:
        mps_tensor = torch.empty(shape, dtype=dtype, device=device)
        alias = torch.mps._host_alias_storage(mps_tensor.untyped_storage())
        cpu_alias = torch.empty((), dtype=dtype, device="cpu").set_(
            alias, mps_tensor.storage_offset(), mps_tensor.size(), mps_tensor.stride()
        )
    except (AttributeError, RuntimeError):
        return None
    return mps_tensor, cpu_alias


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


def _direct_reader(fd: int):
    """Each worker casts at most one quarter of the staging budget at a time."""
    local = threading.local()

    # The caller may create inference tensors. Thread-pool workers do not inherit that mode.
    @torch.inference_mode()
    def read_direct(info: TensorInfo, target: torch.dtype, cpu_alias: torch.Tensor) -> None:
        if info.dtype == target:
            read_into(fd, info.offset, cpu_alias)
            return
        chunk = max(1, _STAGING_BYTES // (4 * info.dtype.itemsize))
        dst = cpu_alias.reshape(-1)
        for start in range(0, info.numel, chunk):
            count = min(info.numel - start, chunk)
            nbytes = count * info.dtype.itemsize
            buf = getattr(local, "buf", None)
            if buf is None or buf.numel() < nbytes:
                buf = local.buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
            raw = buf[:nbytes].view(info.dtype)
            read_into(fd, info.offset + start * info.dtype.itemsize, raw)
            dst[start : start + count].copy_(raw)

    return read_direct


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
        _nocache(file.fileno())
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
        elif torch.Tensor.to is _ORIG_TENSOR_TO and hasattr(torch.mps, "_host_alias_storage"):
            # Ensure recycled pooled MTLBuffers are idle before CPU threads write into them.
            torch.mps.synchronize()
            read_direct = _direct_reader(fd)
            pending = deque()
            staged = 0
            index = 0
            view = mps_dst = cpu_alias = future = result = None
            pool = ThreadPoolExecutor(max_workers=4)
            try:
                for key in keys:
                    if raise_if_cancelled is not None:
                        raise_if_cancelled()
                    while index < len(keys) and len(pending) < _PREFETCH_TENSORS:
                        name = keys[index]
                        info = header[name]
                        target = linear.get(name, torch.float32)
                        stage_size = 0 if info.dtype == target else info.numel * info.dtype.itemsize
                        if pending and stage_size and staged + stage_size > _STAGING_BYTES:
                            break
                        view = _shared_mps_host_view(info.shape, target, device)
                        if view is not None:
                            mps_dst, cpu_alias = view
                            view = None
                            _rdadvise(fd, info.offset, info.numel * info.dtype.itemsize)
                            pending.append(
                                (
                                    mps_dst,
                                    cpu_alias,
                                    pool.submit(read_direct, info, target, cpu_alias),
                                    stage_size,
                                )
                            )
                            mps_dst = cpu_alias = None
                            staged += stage_size
                        else:
                            fallback_size = info.numel * (
                                target.itemsize + (info.dtype.itemsize if info.dtype != target else 0)
                            )
                            if pending and staged + fallback_size > _STAGING_BYTES:
                                break
                            _rdadvise(fd, info.offset, info.numel * info.dtype.itemsize)
                            pending.append((None, None, pool.submit(read, name), fallback_size))
                            staged += fallback_size
                        index += 1
                    mps_dst, cpu_alias, future, size = pending.popleft()
                    result = future.result()
                    state[key] = mps_dst if mps_dst is not None else result.to(device)
                    staged -= size
                    mps_dst = cpu_alias = future = result = None
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
                torch.mps.synchronize()
            except BaseException:
                # Join active workers before dropping shared MTLBuffers, and clear partial state.
                pool.shutdown(wait=True, cancel_futures=True)
                view = mps_dst = cpu_alias = future = result = None
                pending.clear()
                state.clear()
                raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
                pending.clear()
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
    with _fast_meta_init(), torch.device("meta"):
        model = IrisDiT(cfg.model)
    return load_weights(model, Path(checkpoint) / "model.safetensors", device, dtype, raise_if_cancelled)


@contextlib.contextmanager
def begin_async_load_dit(
    checkpoint: str | Path,
    cfg: Config,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    raise_if_cancelled: Callable[[], None] | None = None,
):
    """Yield a main-thread finalizer, or None for the bounded sequential fallback.

    Keep both owners of every shared allocation alive until all writes stop,
    including when the caller abandons the load during prompt encoding.
    """
    if (
        device.type != "mps"
        or torch.Tensor.to is not _ORIG_TENSOR_TO
        or not hasattr(torch.mps, "_host_alias_storage")
    ):
        yield None
        return
    with _fast_meta_init(), torch.device("meta"):
        model = IrisDiT(cfg.model)
    linear = linear_dtypes(model, dtype)
    state, aliases, pending = {}, {}, []
    with open(Path(checkpoint) / "model.safetensors", "rb") as file:
        fd = file.fileno()
        _nocache(fd)
        header = read_header(file)
        read_direct = _direct_reader(fd)
        torch.mps.synchronize()
        pool = ThreadPoolExecutor(max_workers=4)
        try:
            for name, info in sorted(header.items(), key=lambda item: item[1].offset):
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
                target = linear.get(name, torch.float32)
                pair = _shared_mps_host_view(info.shape, target, device)
                if pair is None:
                    state.clear()
                    aliases.clear()
                    yield None
                    return
                state[name], aliases[name] = pair
                del pair
            for name in aliases:
                pending.append(pool.submit(read_direct, header[name], aliases[name].dtype, aliases[name]))

            def finish():
                for future in pending:
                    future.result()
                if raise_if_cancelled is not None:
                    raise_if_cancelled()
                torch.mps.synchronize()
                model.load_state_dict(state, strict=True, assign=True)
                return model.eval().requires_grad_(False)

            yield finish
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            pending.clear()
            aliases.clear()
            state.clear()
