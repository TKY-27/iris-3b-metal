"""A small local HTTP API over the engine (``iris-metal serve``).

Endpoints (JSON unless noted):

    POST   /v1/images              {"prompt", "width", "height", "steps", "cfg_scale",
                                    "seed", "negative_prompt"} -> 202 {"id"}
    POST   /v1/depth?max_side=1024 image file as the body -> 202 {"id"}
    POST   /v1/upscale?budget=1&color_fix=1
                                   image file as the body -> 202 {"id"}
    GET    /v1/jobs/<id>           status, progress (steps; tiles of an upscale), timing, error
                                   and a revision; with ?after=<revision>&wait=<seconds>, answers
                                   once the revision changes or the job ends (at most 10 s)
    GET    /v1/jobs/<id>/image     the result PNG (depth: 16-bit, near = bright)
    DELETE /v1/jobs/<id>           cancel a queued job, a generation at its next step or
                                   an upscale at its next tile (depth runs in one pass)
    GET    /v1/models              offline catalog and free disk space
    POST   /v1/models/download     {"models", "include_dependencies"} -> 202 {"id"}
    POST   /v1/unload              release the resident model when idle (409 while busy)
    GET    /v1/health              the resident model and queue depth

A full queue answers 429; cancelling a queued job frees its place at once.
One worker thread runs the jobs in order, and at most one network is resident:
a request for a different task releases the previous model first, which keeps
a 24 GB Mac out of swap. The HTTP layer uses only the standard library. It binds to
localhost by default and has no authentication: do not expose it to a network.
Any web page the user opens can also reach localhost, so requests that come
from a browser (they carry ``Origin`` or a cross-site ``Sec-Fetch-Site``) or
name a foreign host (DNS rebinding) are refused with 403. Bound to a wildcard
address, the server cannot tell its own names apart and skips the host check.
"""

import contextlib
import inspect
import io
import itertools
import json
import logging
import math
import os
import queue
import re
import socket
import socketserver
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from iris3b.config import SampleConfig
from iris_metal import __version__
from iris_metal.cache import download_patterns, inspect_models
from iris_metal.pipeline import IrisPipeline, release_memory
from iris_metal.tasks import MAX_UPSCALE_ASPECT, check_upscale_input
from iris_metal.turbo import png_info

MAX_JSON_BYTES = 64 * 1024
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_PIXELS = 50_000_000
MAX_PIXELS = 2048 * 2048
MAX_STEPS = 500
MAX_DEPTH_SIDE = 2048
# without the budget, inputs may have at most 512 * 1024 pixels (at most 30 tiles at 4x within 4:1)
MAX_UNBUDGETED_UPSCALE_PIXELS = 512 * 1024
KEEP_FINISHED = 32
MAX_FINISHED_BYTES = 256 * 1024 * 1024
MAX_JOB_WAIT_S = 10  # each long poll holds a thread
MAX_JOB_WAITERS = 16
FINISHED = ("done", "failed", "cancelled")
REQUEST_TIMEOUT_S = 120  # a stalled client cannot hold a handler thread forever
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    # runs on the worker thread and returns a PNG or None for downloads; dropped afterwards with the input it holds
    work: Callable[["Job"], bytes | None] | None
    status: str = "queued"  # queued | running | done | failed | cancelled
    step: int = 0
    steps: int = 0
    error: str | None = None
    png: bytes | None = None
    created: float = field(default_factory=time.time)
    seconds: float | None = None
    metadata: dict | None = None
    _result_metadata: dict | None = field(default=None, init=False, repr=False)
    cancel: threading.Event = field(default_factory=threading.Event)
    revision: int = 0
    changed: threading.Condition | None = None  # the runner's, to wake status waiters

    phase: str | None = None
    model_id: str | None = None
    bytes_done: int | None = None
    bytes_total: int | None = None

    def update(self, **fields) -> None:
        """Set summary fields as one new revision."""
        with self.changed or contextlib.nullcontext():
            for key, value in fields.items():
                setattr(self, key, value)
            self.revision += 1
            if self.changed is not None:
                self.changed.notify_all()

    def on_step(self, step: int, total: int) -> None:
        self.update(step=step, steps=total)
        self.raise_if_cancelled()

    def raise_if_cancelled(self) -> None:
        if self.cancel.is_set():
            raise Cancelled

    def summary(self) -> dict:
        with self.changed or contextlib.nullcontext():
            summary = {
                "id": self.id,
                "kind": self.kind,
                "status": self.status,
                "step": self.step,
                "steps": self.steps,
                "seconds": self.seconds,
                "error": self.error,
                "params": self.params,
                "metadata": self.metadata,
                "revision": self.revision,
            }
            if self.kind == "download":
                summary.update(
                    phase=self.phase,
                    model_id=self.model_id,
                    bytes_done=self.bytes_done,
                    bytes_total=self.bytes_total,
                )
            return summary


def _cancellable(fn, *args, raise_if_cancelled, **kwargs):
    """Allow existing embedders and stand-ins with the original callable signatures."""
    if raise_if_cancelled is not None:
        raise_if_cancelled()
        try:
            inspect.signature(fn).bind(*args, **kwargs, raise_if_cancelled=raise_if_cancelled)
        except (TypeError, ValueError):
            pass
        else:
            kwargs["raise_if_cancelled"] = raise_if_cancelled
    result = fn(*args, **kwargs)
    if raise_if_cancelled is not None:
        raise_if_cancelled()
    return result


class Models:
    """At most one resident network: asking for another task releases the current one."""

    def __init__(
        self,
        pipe: IrisPipeline | None,
        load_task: Callable[..., object],
        load_generation=None,
        defaults=None,
        sources: dict | None = None,
    ):
        self.pipe = pipe
        self._sources = sources or {}
        # Retain only bounded CPU prompt caches.
        self._generation = {} if pipe is None else {getattr(pipe, "model", "original"): pipe}
        self._defaults = defaults or (pipe.cfg.sample if pipe is not None else SampleConfig())
        self._load_generation = load_generation
        self._load_task = load_task
        self._task: tuple[str, object] | None = None

    def catalog(self) -> dict:
        return inspect_models(**self._sources)

    @property
    def resident(self) -> str | None:
        task, pipe = self._task, self.pipe
        if task is not None:
            return task[0]
        return "text-to-image" if pipe is not None and pipe.loaded else None

    def text_to_image(self, model: str = "original") -> IrisPipeline:
        if self._task is not None:
            self._task = None
            release_memory()
        if self.pipe is None or model != getattr(self.pipe, "model", "original"):
            if self.pipe is not None:
                self.pipe.unload()
            if model not in self._generation:
                pipe = self._load_generation(model)
                if isinstance(pipe, IrisPipeline):
                    for other in self._generation.values():
                        if isinstance(other, IrisPipeline) and other.text_cache.key == pipe.text_cache.key:
                            pipe.text_cache = other.text_cache
                            break
                self._generation[model] = pipe
            self.pipe = self._generation[model]
            if model == "original":
                self._defaults = self.pipe.cfg.sample
        return self.pipe

    @property
    def defaults(self):
        return self._defaults

    @property
    def supported_models(self):
        return ["original", "turbo"] if self._load_generation is not None else ["original"]

    @property
    def loaded_model(self):
        return (
            getattr(self.pipe, "model", "original")
            if self.pipe is not None and self.pipe.loaded and self._task is None
            else None
        )

    def unload_all(self) -> None:
        self._task = None
        released = False
        for pipe in self._generation.values():
            if pipe.loaded:
                pipe.unload()  # also releases the allocator cache
                released = True
        if not released:
            release_memory()

    def task(self, name: str, raise_if_cancelled: Callable[[], None] | None = None):
        if self._task is None or self._task[0] != name:
            self._task = None
            released = self.pipe is not None and self.pipe.loaded  # unload() then releases
            if self.pipe is not None:
                self.pipe.unload()
            if not released:
                release_memory()  # e.g. after a different task model
            self._task = (name, _cancellable(self._load_task, name, raise_if_cancelled=raise_if_cancelled))
        return self._task[1]


def _field(body: dict, key: str, default, kinds: tuple[type, ...]):
    value = body.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, kinds):
        raise ValueError(f"{key} must be {'an integer' if kinds == (int,) else 'a number'}")
    return value


def _number(body: dict, key: str, default: float) -> float:
    try:
        return float(_field(body, key, default, (int, float)))
    except OverflowError:  # an integer too large for a float
        raise ValueError(f"{key} must be a finite number") from None


def validate(body, defaults) -> dict:
    """Request JSON -> generation parameters; raises ValueError with a user-facing message."""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    model = body.get("model", "original")
    if model not in ("original", "turbo"):
        raise ValueError("model must be original or turbo")
    if model == "turbo":
        for control in ("steps", "cfg_scale", "negative_prompt", "order", "shift"):
            if body.get(control) is not None:
                raise ValueError(f"{control} does not apply to Turbo; omit sampling controls")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    negative_prompt = body.get("negative_prompt")
    if negative_prompt is not None and not isinstance(negative_prompt, str):
        raise ValueError("negative_prompt must be a string")
    params = {
        "prompt": prompt,
        "model": model,
        "width": _field(body, "width", 1024, (int,)),
        "height": _field(body, "height", 1024, (int,)),
        "steps": _field(body, "steps", defaults.steps, (int,)),
        "cfg_scale": _number(body, "cfg_scale", defaults.cfg_scale),
        "seed": _field(body, "seed", 0, (int,)),
        "negative_prompt": defaults.negative_prompt if negative_prompt is None else negative_prompt,
    }
    if model == "turbo":
        params.update(steps=4, cfg_scale=1.0, negative_prompt="")
    width, height = params["width"], params["height"]
    if width < 16 or height < 16 or width % 16 or height % 16 or width * height > MAX_PIXELS:
        raise ValueError(f"width and height must be multiples of 16 with at most {MAX_PIXELS} pixels")
    if not 1 <= params["steps"] <= MAX_STEPS:
        raise ValueError(f"steps must be in [1, {MAX_STEPS}]")
    if not math.isfinite(params["cfg_scale"]):
        raise ValueError("cfg_scale must be a finite number")
    if not 0 <= params["seed"] < 2**63:
        raise ValueError("seed must be in [0, 2**63)")
    return params


def _flag(query: dict, key: str) -> bool:
    value = query.get(key, "1")
    if value not in ("0", "1", "true", "false"):
        raise ValueError(f"{key} must be 0, 1, true or false")
    return value in ("1", "true")


def depth_params(query: dict) -> dict:
    max_side = int(query.get("max_side", 1024))
    if not 16 <= max_side <= MAX_DEPTH_SIDE:
        raise ValueError(f"max_side must be in [16, {MAX_DEPTH_SIDE}]")
    return {"max_side": max_side}


def upscale_params(query: dict, image: Image.Image) -> dict:
    check_upscale_input(image)
    params = {"budget": _flag(query, "budget"), "color_fix": _flag(query, "color_fix")}
    if not params["budget"] and image.width * image.height > MAX_UNBUDGETED_UPSCALE_PIXELS:
        raise ValueError(
            f"without the budget, inputs may have at most {MAX_UNBUDGETED_UPSCALE_PIXELS} pixels"
        )
    return params


def status_wait(query: dict) -> tuple[int, float] | None:
    """``(after, seconds)`` of a status long poll; None answers at once."""
    if "after" not in query or "wait" not in query:
        return None
    try:
        after, seconds = int(query["after"]), float(query["wait"])
    except ValueError:
        raise ValueError("after must be an integer and wait a number of seconds") from None
    if after < 0 or not seconds >= 0:
        raise ValueError("after and wait must not be negative")
    return after, min(seconds, MAX_JOB_WAIT_S)


def host_name(header: str) -> str:
    """``Host`` header -> the name without port or IPv6 brackets, or ``""`` if malformed."""
    match = re.fullmatch(r"\[([^\[\]]+)\](?::[0-9]+)?|([^:\[\]@/?#\s]+)(?::[0-9]+)?", header)
    return (match[1] or match[2]) if match else ""


def decode_upload(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_UPLOAD_PIXELS:
            raise ValueError(f"images may have at most {MAX_UPLOAD_PIXELS} pixels")
        image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"not a readable image: {exc}") from exc
    return image


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=3, pnginfo=png_info(image))
    return buffer.getvalue()


class JobRunner:
    def __init__(self, models: Models, max_queued: int, idle_unload: float = 0):
        if not 0 <= idle_unload <= threading.TIMEOUT_MAX:
            raise ValueError("invalid idle unload timeout")
        self.idle_unload = idle_unload
        self.models = models
        self.max_queued = max_queued
        self.jobs: dict[str, Job] = {}
        self._pending: deque[Job] = deque()
        self.lock = threading.Condition()  # also wakes status waiters: notify_all
        self.intake = threading.BoundedSemaphore(2)
        self._waiters = threading.BoundedSemaphore(MAX_JOB_WAITERS)
        self.closed = False
        self._ids = itertools.count(1)
        self.worker = threading.Thread(target=self._work, name="iris-worker", daemon=True)
        self.worker.start()

    @property
    def queued(self) -> int:
        with self.lock:
            return len(self._pending)

    @property
    def full(self) -> bool:
        return self.queued >= self.max_queued

    def submit(self, kind: str, params: dict, work: Callable[[Job], bytes | None]) -> Job:
        """Queues a job; raises queue.Full when ``max_queued`` jobs are already waiting."""
        job = Job(id=str(next(self._ids)), kind=kind, params=params, work=work, changed=self.lock)
        with self.lock:
            if self.closed or self.queued >= self.max_queued:
                raise queue.Full
            self.jobs[job.id] = job
            self._pending.append(job)
            self.lock.notify_all()
        return job

    def _evict_finished(self, newest: Job) -> None:
        # Queued cancellations can finish ahead of the running job.
        self.jobs[newest.id] = self.jobs.pop(newest.id)
        finished = [j for j in self.jobs.values() if j.status in FINISHED]
        total = sum(len(job.png or b"") for job in finished)
        for index, old in enumerate(finished[:-1]):
            if len(finished) - index <= KEEP_FINISHED and total <= MAX_FINISHED_BYTES:
                break
            total -= len(old.png or b"")
            del self.jobs[old.id]

    def unload(self) -> bool:
        with self.lock:
            if self.closed or any(job.status not in FINISHED for job in self.jobs.values()):
                return False
            self.models.unload_all()
            return True

    def cancel(self, job: Job) -> None:
        with self.lock:  # a queued job is cancelled at once, not when the worker reaches it
            job.cancel.set()
            if job.status == "queued":
                job.work = None
                self._pending.remove(job)
                job.update(status="cancelled")
                self._evict_finished(job)

    def wait(self, job: Job, after: int, seconds: float) -> dict:
        """``job``'s summary once its revision is not ``after``, it has finished
        or ``seconds`` have passed; at once while too many requests wait."""
        if not self._waiters.acquire(blocking=False):
            return job.summary()
        try:
            with self.lock:
                self.lock.wait_for(
                    lambda: job.revision != after or job.status in FINISHED or self.closed, seconds
                )
                return job.summary()
        finally:
            self._waiters.release()

    def close(self) -> None:
        """Stop intake and let the worker release its models after the last GPU call."""
        with self.lock:
            self.closed = True
            for job in list(self.jobs.values()):
                if job.status not in FINISHED:
                    self.cancel(job)
            self.lock.notify_all()
        if threading.current_thread() is not self.worker:
            self.worker.join(timeout=5)

    def _work(self) -> None:
        try:
            while True:
                with self.lock:
                    timeout = self.idle_unload if self.idle_unload and self.models.resident else None
                    if not self.lock.wait_for(lambda: self._pending or self.closed, timeout):
                        if self.models.resident:
                            try:
                                self.models.unload_all()
                            except Exception:
                                logging.getLogger(__name__).exception("Idle model unload failed")
                        continue
                    if self.closed:
                        return
                    job = self._pending.popleft()
                    job.update(status="running")
                self._run(job)
                del job
        finally:
            self.models.unload_all()

    def _run(self, job: Job) -> None:
        start = time.perf_counter()
        result = error = None
        try:
            job.raise_if_cancelled()
            result, status = job.work(job), "done"
        except Cancelled:
            status = "cancelled"
        except Exception as exc:  # reported to the client; the worker keeps serving
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        with self.lock:
            if job.cancel.is_set():
                status = "cancelled"
            job.update(
                work=None,
                png=result if status == "done" else None,
                metadata=job._result_metadata if status == "done" else None,
                _result_metadata=None,
                error=error if status == "failed" else None,
                seconds=time.perf_counter() - start,
                status=status,
            )
            self._evict_finished(job)


def download_params(body, catalog: dict) -> dict:
    requested = body.get("models") if isinstance(body, dict) else None
    if not isinstance(requested, list) or not requested:
        raise ValueError("models must be a non-empty list of model IDs")
    dependencies = body.get("include_dependencies", True)
    if not isinstance(dependencies, bool):
        raise ValueError("include_dependencies must be a boolean")
    entries = {entry["id"]: entry for entry in catalog["models"]}
    order = []

    def add(mid):
        if not isinstance(mid, str) or mid not in entries:
            raise ValueError("unknown model ID")
        if mid in order:
            return
        if dependencies:
            for dep in entries[mid]["requires"]:
                add(dep)
        order.append(mid)

    for mid in requested:
        add(mid)
    missing = [entries[mid] for mid in order if entries[mid]["state"] == "missing"]
    for entry in missing:
        if Path(entry["repo"]).is_absolute() or Path(entry["repo"]).is_dir():
            raise ValueError(f"{entry['title']} is configured with an incomplete local export")
    needed = sum(entry["expected_bytes"] for entry in missing)
    free = catalog["free_bytes"]
    if needed > free > 0:
        raise ValueError(f"Download needs {needed / 1e9:.2f} GB but only {free / 1e9:.2f} GB are available")
    return {"models": order, "include_dependencies": dependencies}


def _download(job: Job, entry: dict) -> None:
    from huggingface_hub import snapshot_download
    from tqdm.auto import tqdm

    mid = entry["id"]
    lock = threading.Lock()
    last = 0.0
    job.raise_if_cancelled()
    job.update(phase="downloading", model_id=mid, bytes_done=0, bytes_total=entry["expected_bytes"])

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            self.disable = True
            job.raise_if_cancelled()
            # Hub may report file count, network transfer and reconstructed
            # bytes separately. Count only the latter to avoid double counting.
            self.bytes_bar = kwargs.get("unit") == "B" and kwargs.get("desc") != "Downloading bytes"
            super().__init__(*args, **{**kwargs, "disable": True})

        def update(self, n=1):
            nonlocal last
            job.raise_if_cancelled()
            with lock:
                self.n += int(n or 0)
                now = time.monotonic()
                if self.bytes_bar and now - last >= 0.2:
                    last = now
                    job.update(
                        phase="downloading",
                        model_id=mid,
                        bytes_done=self.n,
                        bytes_total=self.total or entry["expected_bytes"],
                    )

    snapshot_download(
        entry["repo"], revision=entry["revision"], allow_patterns=download_patterns(mid), tqdm_class=Progress
    )
    job.raise_if_cancelled()


def download_job(models: Models, params: dict) -> Callable[[Job], None]:
    def work(job: Job) -> None:
        order = params["models"]
        job.update(steps=len(order))
        for index, mid in enumerate(order):
            job.raise_if_cancelled()
            # Recheck after queueing: another job may already have installed it.
            entry = next(m for m in models.catalog()["models"] if m["id"] == mid)
            if entry["state"] != "installed":
                _download(job, entry)
                entry = next(m for m in models.catalog()["models"] if m["id"] == mid)
                if entry["state"] != "installed":
                    raise ValueError(f"Incomplete download for {entry['title']}")
            size = entry["installed_bytes"]
            job.update(
                step=index + 1,
                steps=len(order),
                phase="installed",
                model_id=mid,
                bytes_done=size,
                bytes_total=size,
            )

    return work


def text_to_image_job(
    models: Models, params: dict, default_controls: tuple[str, ...] = ()
) -> Callable[[Job], bytes]:
    def work(job: Job) -> bytes:
        options = dict(params)
        prompt = options.pop("prompt")
        model = options.pop("model", "original")
        if model == "turbo":
            for control in ("steps", "cfg_scale", "negative_prompt"):
                options.pop(control, None)
        pipe = models.text_to_image(model)
        if model == "original" and default_controls:
            # A remote checkpoint's defaults are unknown until its first lazy
            # load. Preserve JSON omissions so cold and warm requests agree.
            for control in default_controls:
                options[control] = getattr(pipe.cfg.sample, control)
            normalized = validate({"prompt": prompt, "model": model, **options}, pipe.cfg.sample)
            job.update(params={**job.params, **normalized})  # never mutated while serialized
            options = {key: value for key, value in normalized.items() if key not in ("prompt", "model")}
        job.raise_if_cancelled()
        image = pipe([prompt], on_step=job.on_step, raise_if_cancelled=job.raise_if_cancelled, **options)[0]
        job.raise_if_cancelled()
        result = png(image)
        metadata = getattr(pipe, "last_metadata", None)
        if job.changed is None:  # standalone synchronous operation
            job.update(metadata=metadata)
        else:
            job._result_metadata = metadata
        return result

    return work


def depth_job(models: Models, image: Image.Image, max_side: int) -> Callable[[Job], bytes]:
    def work(job: Job) -> bytes:
        from iris_metal.tasks import depth_image

        predictor = models.task("depth", job.raise_if_cancelled)
        depth = _cancellable(predictor, image, max_side=max_side, raise_if_cancelled=job.raise_if_cancelled)
        result = depth_image(depth)
        job.raise_if_cancelled()
        return png(result)

    return work


def upscale_job(models: Models, image: Image.Image, budget: bool, color_fix: bool) -> Callable[[Job], bytes]:
    def work(job: Job) -> bytes:
        from iris3b.downstream.restoration import fit_budget

        restorer = models.task("restoration", job.raise_if_cancelled)
        source = fit_budget(image) if budget else image
        tiles, total = itertools.count(), restorer.tile_count(source.size)
        # progress in finished tiles, reported before each; a cancelled upscale stops there
        restorer.on_tile = lambda: job.on_step(next(tiles), total)
        try:
            result = _cancellable(
                restorer, source, color_fix=color_fix, raise_if_cancelled=job.raise_if_cancelled
            )
        finally:
            restorer.on_tile = None
        job.update(step=total)
        return png(result)

    return work


JOB_PATH = re.compile(r"/v1/jobs/([0-9]+)(/image)?")
POST_LIMITS = {
    "/v1/unload": MAX_JSON_BYTES,
    "/v1/models/download": MAX_JSON_BYTES,
    "/v1/images": MAX_JSON_BYTES,
    "/v1/depth": MAX_UPLOAD_BYTES,
    "/v1/upscale": MAX_UPLOAD_BYTES,
}


def make_handler(runner: JobRunner):
    models = runner.models

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def _send(self, status: int, payload: dict | bytes, content_type: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refused(self) -> bool:
            """Answer 403 to browser requests and foreign host names; see the module docstring."""
            bound = self.server.server_name
            allowed = LOOPBACK_HOSTS | {bound}
            host_ok = bound in WILDCARD_HOSTS or host_name(self.headers.get("Host", "")) in allowed
            # a page's fetch carries Origin; its <img> or form carries a cross-site Sec-Fetch-Site
            from_page = "Origin" in self.headers or self.headers.get("Sec-Fetch-Site", "none") != "none"
            if from_page or not host_ok:
                self._send(403, {"error": "requests from web pages or for other host names are refused"})
                return True
            return False

        def _route(self, method) -> None:
            if self._refused():
                return
            try:
                method(urlsplit(self.path))
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client left; nobody to answer
            except Exception as exc:  # a response rather than a dropped connection
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _job(self, path: str, image: bool) -> Job | None:
            match = JOB_PATH.fullmatch(path)
            with runner.lock:
                job = runner.jobs.get(match[1]) if match and bool(match[2]) == image else None
            if job is None:
                self._send(404, {"error": "no such job" if match else "unknown endpoint"})
            return job

        def do_GET(self) -> None:
            self._route(self._get)

        def do_POST(self) -> None:
            self._route(self._post)

        def do_DELETE(self) -> None:
            self._route(self._delete)

        def _get(self, url) -> None:
            if url.path == "/v1/models":
                self._send(200, models.catalog())
                return
            if url.path == "/v1/health":
                with runner.lock:
                    resident, loaded_model, queued = models.resident, models.loaded_model, runner.queued
                self._send(
                    200,
                    {
                        "resident": resident,
                        "queued": queued,
                        "engine_version": __version__,
                        "api_version": 1,
                        "supports_unload": True,
                        "idle_unload_seconds": runner.idle_unload,
                        "supported_models": models.supported_models,
                        "loaded_model": loaded_model,
                        "max_job_wait_seconds": MAX_JOB_WAIT_S,
                        "constraints": {
                            "size_multiple": 16,
                            "min_side": 16,
                            "max_pixels": MAX_PIXELS,
                            "trained_pixels": 1024 * 1024,
                            "max_upscale_aspect": MAX_UPSCALE_ASPECT,
                        },
                    },
                )
                return
            image = url.path.endswith("/image")
            job = self._job(url.path, image)
            if job is None:
                return
            if not image:
                try:
                    wait = status_wait({key: values[-1] for key, values in parse_qs(url.query).items()})
                except ValueError as exc:
                    self._send(400, {"error": str(exc)})
                    return
                self._send(200, job.summary() if wait is None else runner.wait(job, *wait))
            else:
                with runner.lock:
                    result, status = job.png, job.status
                if result is None:
                    self._send(409, {"error": f"job is {status}"})
                else:
                    self._send(200, result, "image/png")

        def _post(self, url) -> None:
            limit = POST_LIMITS.get(url.path)
            if limit is None:
                self._send(404, {"error": "unknown endpoint"})
                return
            raw_length = self.headers.get("Content-Length", "0")
            length = int(raw_length) if re.fullmatch(r"[0-9]+", raw_length) else -1
            if length < 0:
                self._send(400, {"error": "invalid Content-Length"})
                return
            if length > limit:
                self._send(413, {"error": "request too large"})
                return
            if url.path != "/v1/unload" and runner.full:  # before reading and decoding a large upload
                self._send(429, {"error": "queue is full"})
                return
            if not runner.intake.acquire(blocking=False):
                self._send(429, {"error": "request intake is busy"})
                return
            try:
                self._submit(url, length)
            finally:
                runner.intake.release()

        def _submit(self, url, length: int) -> None:
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            try:
                body = self.rfile.read(length)
                if url.path == "/v1/unload":
                    if len(body) != length or json.loads(body or b"{}") != {}:
                        raise ValueError("expected an empty body or {}")
                    if runner.unload():
                        self._send(200, {"resident": None, "loaded_model": None})
                    else:
                        self._send(409, {"error": "engine is busy"})
                    return
                if url.path == "/v1/images":
                    request_body = json.loads(body or b"{}")
                    params = validate(request_body, models.defaults)
                    if params["model"] not in models.supported_models:
                        raise ValueError("Turbo is not configured on this engine")
                    defaults = tuple(
                        control
                        for control in ("steps", "cfg_scale", "negative_prompt")
                        if request_body.get(control) is None
                    )
                    job = runner.submit("image", params, text_to_image_job(models, params, defaults))
                elif url.path == "/v1/models/download":
                    params = download_params(json.loads(body or b"{}"), models.catalog())
                    job = runner.submit("download", params, download_job(models, params))
                elif url.path == "/v1/depth":
                    params = depth_params(query)
                    job = runner.submit("depth", params, depth_job(models, decode_upload(body), **params))
                else:
                    image = decode_upload(body)
                    params = upscale_params(query, image)
                    job = runner.submit("upscale", params, upscale_job(models, image, **params))
            except (ValueError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
                self._send(400, {"error": str(exc)})
                return
            except queue.Full:
                self._send(429, {"error": "queue is full"})
                return
            self._send(202, {"id": job.id})

        def _delete(self, url) -> None:
            job = self._job(url.path, image=False)
            if job is not None:
                runner.cancel(job)
                self._send(200, job.summary())

        def log_message(self, format: str, *args) -> None:  # quiet by default
            pass

    return Handler


class LocalServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # HTTPServer.server_bind resolves the host's FQDN, which can stall for many seconds
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class LocalServer6(LocalServer):
    address_family = socket.AF_INET6


def _watch_parent(pid: int, server: LocalServer, stop: threading.Event) -> None:
    direct = os.getppid() == pid
    while not stop.wait(1):
        if direct and os.getppid() != pid:
            break
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            continue  # the process exists
    else:
        return
    server.shutdown()


def serve(
    models: Models,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_queued: int = 8,
    idle_unload: float = 0,
    parent_pid: int | None = None,
) -> None:
    if parent_pid is None and os.environ.get("IRIS_PARENT_PID"):
        parent_pid = int(os.environ["IRIS_PARENT_PID"])
    if parent_pid is not None and not 0 < parent_pid < 2**31:
        raise ValueError("parent PID must be a positive process ID")
    server_type = LocalServer6 if ":" in host else LocalServer
    runner = JobRunner(models, max_queued, idle_unload)
    stop = threading.Event()
    try:
        with server_type((host, port), make_handler(runner)) as server:
            print(
                f"iris-metal serving on http://{f'[{host}]' if ':' in host else host}:{server.server_port}",
                flush=True,
            )
            if parent_pid is not None:
                threading.Thread(
                    target=_watch_parent,
                    args=(parent_pid, server, stop),
                    name="iris-parent",
                    daemon=True,
                ).start()
            server.serve_forever()
    finally:
        stop.set()
        runner.close()
