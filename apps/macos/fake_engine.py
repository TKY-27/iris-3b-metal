"""The real `iris-metal serve` HTTP layer over stand-in models, for working on
the app without a GPU or model downloads. CPU only; images are synthetic.

    python apps/macos/fake_engine.py [--port 8765] [--step-seconds 0.05] [--load-seconds 0]
        [--missing turbo] [--download-seconds 1]

It also serves the model hub (`GET /v1/models`, `POST /v1/models/download`) with
stand-in downloads that only count bytes.
"""

import argparse
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

from iris_metal.server import Job, JobRunner, LocalServer, Models, make_handler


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


GB = 1_000_000_000
# id, title, repo, revision, size, requires: the shape of `GET /v1/models`
CATALOG = [
    ("qwen3_vl", "Qwen3-VL-4B Text Encoder", "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17", int(8.875 * GB), []),
    ("turbo", "Iris-3B Turbo", "speridlabs/iris-3b", "adc05b909fb05d4276d26aae5a52b36406b2ef26", int(5.975 * GB), ["qwen3_vl"]),
    ("original", "Iris-3B Original", "speridlabs/iris-3b", "7445443349bc9abe3c96f01ff793e2098ca012b3", int(5.975 * GB), ["qwen3_vl"]),
    ("depth", "Iris-3B Depth", "speridlabs/iris-3b", "7445443349bc9abe3c96f01ff793e2098ca012b3", int(1.2 * GB), []),
    ("upscaler", "Iris-3B Restoration", "speridlabs/iris-3b", "7445443349bc9abe3c96f01ff793e2098ca012b3", int(1.2 * GB), []),
]


class FakeModelStore:
    """Which stand-in models are "downloaded"; downloads only count bytes."""

    def __init__(self, missing: set[str], download_seconds: float):
        self.installed = {entry[0] for entry in CATALOG} - missing
        self.download_seconds = download_seconds
        self.lock = threading.Lock()

    def catalog(self) -> dict:
        with self.lock:
            installed = set(self.installed)
        models = []
        for model_id, title, repo, revision, size, requires in CATALOG:
            state = "installed" if model_id in installed else "missing"
            models.append({
                "id": model_id, "title": title, "state": state,
                "ready": state == "installed" and all(dep in installed for dep in requires),
                "installed_bytes": size if state == "installed" else 0, "expected_bytes": size,
                "requires": requires, "repo": repo, "revision": revision,
                "url": f"https://huggingface.co/{repo}",
            })
        return {"free_bytes": 85 * GB, "cache_dir": "~/.cache/huggingface/hub", "models": models}

    def plan(self, ids: list[str], include_dependencies: bool) -> list[tuple[str, int]]:
        sizes = {entry[0]: entry for entry in CATALOG}
        unknown = [model_id for model_id in ids if model_id not in sizes]
        if unknown:
            raise ValueError(f"unknown models: {', '.join(unknown)}")
        wanted = []
        for model_id in ids:
            for need in ([*sizes[model_id][5], model_id] if include_dependencies else [model_id]):
                if need not in wanted and need not in self.installed:
                    wanted.append(need)
        return [(model_id, sizes[model_id][4]) for model_id in wanted]

    def job(self, plan: list[tuple[str, int]]):
        def work(job) -> bytes:
            total = sum(size for _, size in plan)
            done = 0
            for model_id, size in plan:
                for tick in range(1, 11):
                    job.raise_if_cancelled()
                    time.sleep(self.download_seconds / 10)
                    job.download = {"phase": "downloading", "model_id": model_id,
                                    "bytes_done": done + size * tick // 10, "bytes_total": total}
                    job.update(step=tick, steps=10)
                done += size
                with self.lock:
                    self.installed.add(model_id)
            return b""

        return work


# summaries of download jobs carry their progress; the real server adds these fields itself
_summary = Job.summary
Job.summary = lambda job: {**_summary(job), **getattr(job, "download", {})}


def with_model_hub(handler, runner: JobRunner, store: FakeModelStore):
    class Handler(handler):
        def _get(self, url) -> None:
            if url.path == "/v1/models":
                self._send(200, store.catalog())
            else:
                super()._get(url)

        def _post(self, url) -> None:
            if url.path != "/v1/models/download":
                super()._post(url)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                plan = store.plan(list(body.get("models", [])), bool(body.get("include_dependencies", True)))
            except (ValueError, TypeError) as exc:
                self._send(400, {"error": str(exc)})
                return
            job = runner.submit("download", {"models": [model_id for model_id, _ in plan]}, store.job(plan))
            self._send(202, {"id": job.id})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--step-seconds", type=float, default=0.05)
    parser.add_argument("--load-seconds", type=float, default=0.0, help="delay before the first step")
    parser.add_argument("--missing", default="turbo", help="comma-separated model ids that start not downloaded")
    parser.add_argument("--download-seconds", type=float, default=1.0, help="time each stand-in download takes")
    args = parser.parse_args()
    models = Models(
        FakePipeline(args.step_seconds, args.load_seconds),
        lambda task: fake_depth if task == "depth" else FakeRestorer(args.step_seconds * 10),
        lambda model: FakePipeline(args.step_seconds, args.load_seconds, model),
    )
    runner = JobRunner(models, 8)
    store = FakeModelStore({name for name in args.missing.split(",") if name}, args.download_seconds)
    server = LocalServer(("127.0.0.1", args.port), with_model_hub(make_handler(runner), runner, store))
    print(f"fake engine on http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
