"""The real `iris-metal serve` HTTP layer over stand-in models, for working on
the app without a GPU or model downloads. CPU only; images are synthetic.

    python apps/macos/fake_engine.py [--port 8765] [--step-seconds 0.05] [--load-seconds 0]
        [--missing turbo] [--download-seconds 1] [--engine-version 1.0.0] [--no-unload]

It also serves the model hub (`GET /v1/models`, `POST /v1/models/download`) through
`iris_metal.server`'s real handlers with stand-in downloads that only count bytes, and
`POST /v1/unload` with `supports_unload` in the health answer, as engines from 1.0 do
(`--no-unload` answers like an older engine). Depth and upscaling take the real
`?max_side=` and `?budget=&color_fix=` queries.
"""

import argparse
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageFilter

from iris_metal import server as server_module
from iris_metal.cache import MODEL_SPECS
from iris_metal.server import POST_LIMITS, Job, JobRunner, LocalServer, Models, make_handler


class FakePipeline:
    cfg = SimpleNamespace(sample=SimpleNamespace(steps=100, cfg_scale=3.0, negative_prompt=""))
    loaded = True

    def __init__(self, step_seconds: float, load_seconds: float, model="original"):
        self.step_seconds = step_seconds
        self.load_seconds = load_seconds
        self.model = model

    def __call__(self, prompts, height, width, steps=None, on_step=None, seed=0, **kwargs):
        self.loaded = True
        steps = 4 if self.model == "turbo" else (steps or 100)
        time.sleep(self.load_seconds)  # the app shows this as preparing
        for step in range(1, steps + 1):
            time.sleep(self.step_seconds)
            on_step(step, steps)
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:height, 0:width]
        base = rng.uniform(0, 255, 3)
        rgb = np.stack([(base[i] + 80 * np.sin((x + y * (i + 1)) / 97 + i)) % 255 for i in range(3)], -1)
        return [Image.fromarray(rgb.astype(np.uint8))]

    def unload(self):
        self.loaded = False


def fake_depth(image, max_side):
    gray = np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(8)), dtype=np.float32)
    return gray / 127.5 - 1


class FakeRestorer:
    on_tile = None

    def __init__(self, tile_seconds: float):
        self.tile_seconds = tile_seconds

    def tile_count(self, size):
        return max(1, (size[0] // 256) * (size[1] // 256))

    def __call__(self, image, color_fix=True):
        for _ in range(self.tile_count(image.size)):
            if self.on_tile is not None:
                self.on_tile()
            time.sleep(self.tile_seconds)
        return image.convert("RGB").resize((image.width * 4, image.height * 4), Image.Resampling.LANCZOS)


class FakeModelStore:
    """Stand-in catalog and byte-counting downloader using ``MODEL_SPECS``."""

    def __init__(self, missing: set[str], download_seconds: float):
        self.installed = set(MODEL_SPECS) - missing
        self.download_seconds = download_seconds
        self.lock = threading.Lock()

    def catalog(self) -> dict:
        with self.lock:
            installed = set(self.installed)
        models = []
        for mid, spec in MODEL_SPECS.items():
            is_installed = mid in installed
            size = spec["expected_bytes"] if is_installed else 0
            models.append(
                dict(
                    spec,
                    id=mid,
                    state="installed" if is_installed else "missing",
                    installed_bytes=size,
                    ready=is_installed and installed.issuperset(spec["requires"]),
                )
            )
        return {"free_bytes": 85_000_000_000, "cache_dir": "~/.cache/huggingface/hub", "models": models}

    def download(self, job: Job, entry: dict) -> None:
        mid = entry["id"]
        total = entry["expected_bytes"]
        for tick in range(1, 11):
            job.raise_if_cancelled()
            time.sleep(self.download_seconds / 10)
            job.update(
                phase="downloading",
                model_id=mid,
                bytes_done=total * tick // 10,
                bytes_total=total,
            )
        with self.lock:
            self.installed.add(mid)


def with_unload(handler: type, runner: JobRunner) -> type:
    """``handler`` plus ``POST /v1/unload``; a server that has its own unload keeps it."""
    models = runner.models

    class Handler(handler):
        def _send(self, status, payload, content_type="application/json"):
            if urlsplit(self.path).path == "/v1/health" and isinstance(payload, dict):
                payload.setdefault("supports_unload", True)
            super()._send(status, payload, content_type)

        def _post(self, url):
            if url.path != "/v1/unload" or "/v1/unload" in POST_LIMITS:
                super()._post(url)
                return
            with runner.lock:
                busy = any(job.status in ("queued", "running") for job in runner.jobs.values())
            if busy:
                self._send(409, {"error": "a request is running"})
                return
            released = models.resident
            models._task = None
            if models.pipe is not None:
                models.pipe.unload()
            self._send(200, {"released": released})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--step-seconds", type=float, default=0.05)
    parser.add_argument("--load-seconds", type=float, default=0.0, help="delay before the first step")
    parser.add_argument(
        "--missing", default="turbo", help="comma-separated model ids that start not downloaded"
    )
    parser.add_argument(
        "--download-seconds", type=float, default=1.0, help="time each stand-in download takes"
    )
    parser.add_argument("--engine-version", help="the version the health answer reports")
    parser.add_argument("--no-unload", action="store_true", help="answer like an engine before 1.0")
    args = parser.parse_args()
    if args.engine_version:
        server_module.__version__ = args.engine_version
    models = Models(
        FakePipeline(args.step_seconds, args.load_seconds),
        lambda task: fake_depth if task == "depth" else FakeRestorer(args.step_seconds * 10),
        lambda model: FakePipeline(args.step_seconds, args.load_seconds, model),
    )
    store = FakeModelStore({name for name in args.missing.split(",") if name}, args.download_seconds)
    models.catalog = store.catalog
    server_module._download = store.download
    runner = JobRunner(models, 8)
    handler = make_handler(runner)
    if not args.no_unload:
        handler = with_unload(handler, runner)
    server = LocalServer(("127.0.0.1", args.port), handler)
    print(f"fake engine on http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
