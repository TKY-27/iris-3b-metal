"""Text-to-image generation with Iris-3B on an Apple GPU."""

import gc
import itertools
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from iris3b.flow.solver import FlowDPMSolver
from iris3b.models.dit import IrisDiT
from iris3b.sampling import generate_few_step
from iris_metal.loading import begin_async_load_dit, load_config, load_dit
from iris_metal.model import MetalIris, require_finite
from iris_metal.text import StreamingQwen3VLEncoder
from iris_metal.turbo import (
    UPSTREAM_REVISION,
    attach_metadata,
    checkpoint_revision,
    checkpoint_sha256,
    load_sigmas,
    recipe_hash,
)

Encoding = tuple[torch.Tensor, torch.Tensor]  # (states, mask)


_ORIG_LOAD_DIT = load_dit


class _Entry(tuple):
    """Keep the (states, mask) interface, even for batches larger than the LRU."""

    _serials = itertools.count()

    def __new__(cls, pair):
        entry = super().__new__(cls, pair)
        entry.serial = next(cls._serials)
        return entry


class _Encodings(OrderedDict):
    def __setitem__(self, key, pair):
        super().__setitem__(key, _Entry(pair))


class TextCache:
    """CPU prompt state shared by compatible pipelines on the serial GPU worker."""

    def __init__(self):
        self.encoder: StreamingQwen3VLEncoder | None = None
        self.encodings = _Encodings()
        self.key = None


def _redact_home(path: Path) -> str:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(Path.home().resolve())
    except ValueError:
        return str(resolved)
    return "~" if str(rel) == "." else f"~/{rel.as_posix()}"


def release_memory() -> None:
    """Return freed GPU memory to the system, e.g. after dropping a model."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def to_images(samples: torch.Tensor, *, clamped: bool = False) -> list[Image.Image]:
    """``[B, 3, H, W]`` in ``[-1, 1]`` -> 8-bit RGB images (round to nearest).

    ``clamped`` skips the clamp for samples already within ``[-1, 1]``.
    """
    if not clamped:
        samples = samples.clamp(-1, 1)
    pixels = ((samples + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu()
    return [Image.fromarray(x.numpy()) for x in pixels]


class StepReporter:
    """Reports each sampling step once the GPU has finished it.

    The host queues steps far ahead of the GPU, so a callback run when a step is
    queued would show progress that has not happened and would check for
    cancellation after the last step had already been queued. Each step records
    an event and the next step waits for it, which keeps one step queued and the
    GPU busy.
    """

    def __init__(
        self,
        total: int,
        on_step: Callable[[int, int], None] | None,
        device: torch.device,
        raise_if_cancelled: Callable[[], None] | None = None,
    ):
        self.raise_if_cancelled = raise_if_cancelled
        self.total = total
        self.on_step = on_step
        self.use_events = device.type == "mps" and on_step is not None
        self.done = 0
        self._events = [torch.mps.Event(), torch.mps.Event()] if self.use_events else []
        self._slot = 0
        self._pending: torch.mps.Event | None = None

    def before_step(self) -> None:
        if self.raise_if_cancelled is not None:
            self.raise_if_cancelled()

    def queued(self) -> None:
        """Call after queuing a step."""
        if not self.use_events:  # CPU runs synchronously, or no progress callback was given
            self._report()
            return
        event = self._events[self._slot]
        self._slot ^= 1
        event.record()
        if self._pending is not None:
            self._pending.synchronize()
            self._report()
        self._pending = event

    def finish(self) -> None:
        """Wait for the last queued step and report it."""
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
            self._report()

    def _report(self) -> None:
        self.done += 1
        if self.on_step is not None:
            self.on_step(self.done, self.total)


class IrisPipeline:
    """Loads the diffusion model on first use and keeps it resident.

    Prompts are encoded by streaming the text encoder layer by layer, so it
    never holds more than one layer; the encodings of the most recent texts
    are kept on the CPU.
    """

    ENCODING_CACHE_SIZE = 16
    ADAPTED_CACHE_SIZE = 4

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "mps",
        attention_dtype: torch.dtype = torch.float16,
        *,
        text_cache: TextCache | None = None,
    ):
        self.checkpoint = Path(checkpoint)
        self.cfg = load_config(self.checkpoint)
        self.sigmas = load_sigmas(self.checkpoint)
        self.model = "turbo" if self.sigmas is not None else "original"
        self.last_metadata: dict | None = None
        self.device = torch.device(device)
        self.attention_dtype = attention_dtype
        self.text_cache = text_cache if text_cache is not None else TextCache()
        key = (self.cfg.text_encoder, self.device)
        if self.text_cache.key is not None and self.text_cache.key != key:
            raise ValueError("shared text cache requires the same text encoder and device")
        self.text_cache.key = key
        self._engine: MetalIris | torch.nn.Module | None = None
        self._adapted: dict[tuple[str, ...], tuple[tuple, torch.Tensor]] = {}
        self._conditioning_identity: tuple | None = None
        self._cache_budget: int | None = None

    @property
    def _encodings(self):
        return self.text_cache.encodings

    @property
    def _text_encoder(self):
        return self.text_cache.encoder

    @_text_encoder.setter
    def _text_encoder(self, encoder):
        self.text_cache.encoder = encoder

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def unload(self) -> None:
        """Release the diffusion model; the next generation loads it again."""
        self._adapted.clear()
        self._conditioning_identity = None
        if self._engine is not None:
            if isinstance(self._engine, MetalIris):
                self._engine.clear_caches()
            self._engine = None
            release_memory()

    @property
    def engine(self) -> MetalIris | torch.nn.Module:
        return self._load()

    def _make_engine(self, dit):
        attention = torch.bfloat16 if self.model == "turbo" else self.attention_dtype
        return MetalIris(dit, attention_dtype=attention, release_folded=True)

    def _load(self, **cancel) -> MetalIris | torch.nn.Module:
        if self._engine is None:
            if self.model == "turbo":
                cancel["dtype"] = torch.bfloat16
            self._engine = self._make_engine(load_dit(self.checkpoint, self.cfg, self.device, **cancel))
        return self._engine

    def _prepare(self, texts: list[str], **cancel):
        if (
            self._engine is None
            and self.device.type == "mps"
            and (load_dit is _ORIG_LOAD_DIT or getattr(load_dit, "_wraps_orig_load_dit", False))
            and any(text not in self._encodings for text in texts)
        ):
            dtype = torch.bfloat16 if self.model == "turbo" else torch.float16
            with begin_async_load_dit(self.checkpoint, self.cfg, self.device, dtype, **cancel) as finish:
                encodings = self.encode(texts, **cancel)
                if finish is not None:
                    self._engine = self._make_engine(finish())
        else:
            encodings = self.encode(texts, **cancel)
        return encodings, self._load(**cancel)

    def encode(self, texts: list[str], **cancel) -> list[Encoding]:
        """Text-encoder ``(states, mask)`` of each text; missing ones are encoded in one pass.
        ``raise_if_cancelled``, if given, may stop the encoder between layers."""
        for text in texts:
            if text in self._encodings:
                self._encodings.move_to_end(text)
        missing = list(dict.fromkeys(text for text in texts if text not in self._encodings))
        if missing:
            if self._text_encoder is None:
                self._text_encoder = StreamingQwen3VLEncoder(self.cfg.text_encoder, self.device)
            encoding = self._text_encoder.encode(missing, **cancel)
            for i, text in enumerate(missing):
                # clones, so an evicted entry does not keep its whole batch alive
                self._encodings[text] = (
                    encoding.embeddings[i : i + 1].clone(),
                    encoding.mask[i : i + 1].clone(),
                )
        result = [self._encodings[text] for text in texts]
        if result and self._cache_budget is None:
            self._cache_budget = self.ENCODING_CACHE_SIZE * self._encoding_bytes(result[0])
        while len(self._encodings) > self.ENCODING_CACHE_SIZE:
            evicted = next(iter(self._encodings))
            self._encodings.pop(evicted)
            self._drop_adapted(evicted)
        self._trim_cache()
        return result

    @staticmethod
    def _encoding_bytes(tensors) -> int:
        return sum(t.numel() * t.element_size() for t in tensors)

    def _drop_adapted(self, text: str) -> None:
        for batch in list(self._adapted):
            if text in batch:
                self._adapted.pop(batch)

    def _trim_cache(self) -> None:
        # Keep adapted residency small: saving adapter work should not displace
        # several expensive raw Qwen encodings from the shared byte budget.
        while len(self._adapted) > self.ADAPTED_CACHE_SIZE:
            self._adapted.pop(next(iter(self._adapted)))
        if self._cache_budget is None:
            return

        def used():
            return sum(self._encoding_bytes(e) for e in self._encodings.values()) + sum(
                self._encoding_bytes((e[1],)) for e in self._adapted.values()
            )

        while used() > self._cache_budget:
            if self._encodings:
                evicted = next(iter(self._encodings))
                self._encodings.pop(evicted)
                self._drop_adapted(evicted)
            elif self._adapted:
                self._adapted.pop(next(iter(self._adapted)))
            else:
                break

    def _conditioning(
        self, texts: list[str], encodings: list[Encoding], engine: MetalIris | IrisDiT
    ) -> torch.Tensor:
        if hasattr(engine, "encode_text"):
            dit, precision, adapt = (
                engine.dit,
                (engine.dtype, engine.text_dtype, engine.attention_dtype),
                engine.encode_text,
            )
        else:  # Turbo: upstream adapter under BF16 autocast
            dit, precision = engine, (torch.bfloat16,)

            def adapt(states, mask):
                states = states.to(device=self.device, dtype=next(engine.parameters()).dtype)
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    return engine.embed_text(states, mask.to(self.device))

        adapter = getattr(dit, "y_embedder", None)
        position = getattr(dit, "y_pos_embedding", None)
        try:
            adapter_versions = (
                tuple((id(t), t._version) for t in (*adapter.parameters(), *adapter.buffers()))
                if adapter is not None
                else ()
            )
            position_version = (id(position), position._version) if position is not None else None
        except RuntimeError:
            # Inference-mode parameters have no mutation counter.
            states, mask = (torch.cat(parts) for parts in zip(*encodings, strict=True))
            return adapt(states, mask)
        identity = (
            id(engine),
            id(dit),
            str(self.checkpoint),
            repr(self.cfg),
            *precision,
            adapter_versions,
            position_version,
        )
        if identity != self._conditioning_identity:
            self._adapted.clear()
            self._conditioning_identity = identity
        # Inference-mode tensors have no version counter. Do not cache those:
        # their callers can mutate them inside inference_mode without a version.
        try:
            versions = [(entry.serial, entry[0]._version, entry[1]._version) for entry in encodings]
        except (RuntimeError, AttributeError):
            states, mask = (torch.cat(parts) for parts in zip(*encodings, strict=True))
            return adapt(states, mask)
        # A hit must retain the original batch shape, order and duplicate rows:
        # partial reuse could change GEMM rounding even before bucketing.
        batch, signature = tuple(texts), tuple(versions)
        if batch not in self._adapted or self._adapted[batch][0] != signature:
            states, mask = (torch.cat(parts) for parts in zip(*encodings, strict=True))
            tokens = adapt(states, mask)
            self._adapted[batch] = (signature, tokens.detach().clone())
        result = torch.cat([self._adapted[batch][1]])
        self._adapted[batch] = self._adapted.pop(batch)
        self._trim_cache()
        return result

    @torch.no_grad()
    def __call__(
        self,
        prompts: list[str],
        height: int = 1024,
        width: int = 1024,
        steps: int | None = None,
        cfg_scale: float | None = None,
        seed: int = 0,
        negative_prompt: str | None = None,
        on_step: Callable[[int, int], None] | None = None,
        raise_if_cancelled: Callable[[], None] | None = None,
    ) -> list[Image.Image]:
        """``raise_if_cancelled``, if given, runs while the prompt is encoded and the
        model loaded, before ``on_step`` can; raising there stops the request."""
        self.last_metadata = None
        # omitted unless given, for encoders without it
        cancel = {} if raise_if_cancelled is None else {"raise_if_cancelled": raise_if_cancelled}
        if self.model == "turbo":
            if any(value is not None for value in (steps, cfg_scale, negative_prompt)):
                raise ValueError(
                    "Turbo uses its fixed four-step recipe; steps, CFG and negative prompt do not apply"
                )
            return self._turbo(prompts, height, width, seed, on_step, cancel)
        sample = self.cfg.sample
        steps = sample.steps if steps is None else steps
        cfg_scale = sample.cfg_scale if cfg_scale is None else cfg_scale
        negative_prompt = sample.negative_prompt if negative_prompt is None else negative_prompt

        guided = cfg_scale != 1.0
        encodings, engine = self._prepare([*prompts, negative_prompt] if guided else prompts, **cancel)
        cond = self._conditioning(prompts, encodings[: len(prompts)], engine)
        uncond = (
            self._conditioning([negative_prompt], [encodings[-1]], engine).expand_as(cond) if guided else None
        )

        reporter = StepReporter(steps, on_step, self.device, **cancel)

        def velocity(x: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
            reporter.before_step()
            out = engine(x, t, text)
            reporter.queued()
            return out

        # CPU noise: same start on every Mac
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(len(prompts), 3, height, width, generator=generator)
        solver = FlowDPMSolver(
            velocity,
            num_timesteps=self.cfg.flow.num_train_timesteps,
            cfg_scale=cfg_scale,
            cfg_interval=tuple(sample.cfg_interval),
            prediction=self.cfg.flow.prediction,
            reuse_cfg_text=True,  # MetalIris never writes its text
        )
        x = solver.sample(
            noise.to(self.device),
            cond,
            uncond,
            steps=steps,
            order=sample.order,
            shift=self.cfg.flow.shift,
        )
        reporter.finish()
        images = to_images(require_finite(x))
        self._metadata(images, prompts, height, width, seed, steps, cfg_scale, negative_prompt)
        return images

    def _metadata(self, images, prompts, height, width, seed, steps, cfg_scale, negative_prompt):
        metadata = {
            "model": self.model,
            "checkpoint": _redact_home(self.checkpoint),
            "config_sha256": recipe_hash(self.checkpoint, "config.yaml"),
            "hf_revision": checkpoint_revision(self.checkpoint),
            "checkpoint_sha256": checkpoint_sha256(self.checkpoint),
            "prompt": prompts,
            "width": width,
            "height": height,
            "seed": seed,
            "noise": "torch-cpu-fp32",
            "steps": steps,
            "cfg_scale": cfg_scale,
            "negative_prompt": negative_prompt,
            "sampler": "deterministic-flow-euler" if self.model == "turbo" else "flow-dpm-solver++",
            "precision": "bf16-linear-fp32-parameter-bf16-autocast"
            if self.model == "turbo"
            else "mixed-fp16-bf16-fp32",
        }
        if self.model == "turbo":
            metadata.update(
                {
                    "sigmas": list(self.sigmas),
                    "upstream_revision": UPSTREAM_REVISION,
                    "distill_sha256": recipe_hash(self.checkpoint, "distill.yaml"),
                }
            )
        else:
            metadata.update(
                {
                    "order": self.cfg.sample.order,
                    "shift": self.cfg.flow.shift,
                    "cfg_interval": list(self.cfg.sample.cfg_interval),
                    "attention_dtype": str(self.attention_dtype),
                }
            )
        self.last_metadata = metadata
        attach_metadata(images, metadata)

    def _turbo(self, prompts, height, width, seed, on_step, cancel):
        # Preserve official BF16 linear weights + FP32 non-linear parameters on
        # the unified MetalIris engine (BF16 trunk + BF16 attention; FP16 failed
        # the release typography gate).
        encodings, model = self._prepare(prompts, **cancel)
        reporter = StepReporter(len(self.sigmas), on_step, self.device, **cancel)
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(len(prompts), 3, height, width, generator=generator)

        if isinstance(model, MetalIris):
            cond = self._conditioning(prompts, encodings, model)
            x = noise.to(device=self.device, dtype=torch.float32)
            sigmas = self.sigmas
            num_train_timesteps = self.cfg.flow.num_train_timesteps
            prediction = self.cfg.flow.prediction
            sigma = torch.full((x.shape[0], 1, 1, 1), sigmas[0], device=x.device, dtype=torch.float32)
            for i in range(len(sigmas)):
                t = sigma.flatten() * num_train_timesteps
                reporter.before_step()
                out = model(x, t, cond)
                reporter.queued()
                clean = out if prediction == "x" else x - sigma * out
                del out
                if i + 1 < len(sigmas):
                    implied_noise = (x - (1 - sigma) * clean) / sigma
                    sigma = torch.full_like(sigma, sigmas[i + 1])
                    x = (1 - sigma) * clean + sigma * implied_noise
                    del clean, implied_noise
            reporter.finish()
            images = to_images(require_finite(clean), clamped=False)
        else:
            # Fallback for unit tests that monkeypatch self._engine with a non-MetalIris stub.
            class CachedEncoder:
                def encode(self, texts):
                    states, mask = (torch.cat(parts) for parts in zip(*encodings, strict=True))
                    return SimpleNamespace(embeddings=states, mask=mask)

            class ReportingModel:
                cfg = model.cfg

                def parameters(self):
                    return model.parameters()

                def __call__(self, x, t, y, y_mask):
                    reporter.before_step()
                    out = model(x, t, y, y_mask=y_mask)
                    reporter.queued()
                    return out

            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                x = generate_few_step(
                    ReportingModel(),
                    CachedEncoder(),
                    prompts,
                    height,
                    width,
                    list(self.sigmas),
                    device=self.device,
                    noise=noise,
                    num_train_timesteps=self.cfg.flow.num_train_timesteps,
                    prediction=self.cfg.flow.prediction,
                    check=require_finite,
                )
            reporter.finish()
            images = to_images(x, clamped=True)
        self._metadata(images, prompts, height, width, seed, len(self.sigmas), 1.0, "")
        return images
