import http.client
import io
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from iris_metal import __version__
from iris_metal.server import JobRunner, LocalServer, Models, host_name, make_handler, validate

DEFAULTS = SimpleNamespace(steps=100, cfg_scale=3.0, negative_prompt="")


class FakePipeline:
    """Calls on_step like the real pipeline; ``gate`` pauses a job mid-way."""

    def __init__(self):
        self.cfg = SimpleNamespace(sample=DEFAULTS)
        self.loaded = True
        self.gate = threading.Event()
        self.gate.set()

    def __call__(self, prompts, height, width, steps, on_step, **kwargs):
        for step in range(1, steps + 1):
            self.gate.wait(5)
            on_step(step, steps)
        if prompts[0] == "explode":
            raise RuntimeError("boom")
        return [Image.new("RGB", (width, height))]

    def unload(self):
        self.loaded = False


class FakeDepth:
    def __call__(self, image, max_side):
        return np.linspace(-1, 1, image.width * image.height).reshape(image.height, image.width)


class FakeRestorer:
    """Three tiles, calling on_tile before each like the real restorer."""

    on_tile = None
    tiles_run = 0

    def tile_count(self, size):
        return 3

    def __call__(self, image, color_fix=True):
        for _ in range(3):
            self.on_tile()
            self.tiles_run += 1
        return image.resize((image.width * 4, image.height * 4))


@pytest.fixture
def server():
    pipe = FakePipeline()
    pipe.restorer = FakeRestorer()
    models = Models(pipe, load_task=lambda task: FakeDepth() if task == "depth" else pipe.restorer)
    pipe.runner = JobRunner(models, max_queued=2)
    httpd = LocalServer(("127.0.0.1", 0), make_handler(pipe.runner))
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    yield pipe, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    pipe.gate.set()
    pipe.runner.close()


def request(url, method="GET", body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_for(base, job_id, status):
    for _ in range(200):
        _, body = request(f"{base}/v1/jobs/{job_id}")
        if json.loads(body)["status"] == status:
            return json.loads(body)
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} never reached {status}")


def test_validate_rejects_bad_sizes_and_prompts():
    with pytest.raises(ValueError, match="multiples of 16"):
        validate({"prompt": "x", "width": 1000}, DEFAULTS)
    with pytest.raises(ValueError, match="prompt"):
        validate({"prompt": "  "}, DEFAULTS)
    assert validate({"prompt": "x"}, DEFAULTS)["steps"] == 100
    with pytest.raises(ValueError, match="cfg_scale"):
        validate(json.loads('{"prompt": "x", "cfg_scale": NaN}'), DEFAULTS)
    for seed in (-1, 2**63):
        with pytest.raises(ValueError, match="seed"):
            validate({"prompt": "x", "seed": seed}, DEFAULTS)


def test_health_reports_engine_and_api_versions(server):
    _, base = server
    status, body = request(f"{base}/v1/health")
    assert status == 200
    assert json.loads(body) == {
        "resident": "text-to-image",
        "queued": 0,
        "engine_version": __version__,
        "api_version": 1,
        "supports_unload": True,
        "idle_unload_seconds": 0,
        "supported_models": ["original"],
        "loaded_model": "original",
        "max_job_wait_seconds": 10,
        "constraints": {
            "size_multiple": 16,
            "min_side": 16,
            "max_pixels": 4194304,
            "trained_pixels": 1048576,
            "max_upscale_aspect": 4,
        },
    }


@pytest.mark.parametrize(
    "body",
    [["fox"], "fox", {"prompt": "x", "width": 1e999}, {"prompt": "x", "width": 1024.5},
     {"prompt": "x", "steps": True}, {"prompt": "x", "seed": "7"}, {"prompt": "x", "negative_prompt": 3}],
)  # fmt: skip
def test_validate_rejects_malformed_bodies(body):
    with pytest.raises(ValueError):
        validate(body, DEFAULTS)


def test_validate_treats_null_as_default():
    params = validate({"prompt": "x", "negative_prompt": None, "seed": None}, DEFAULTS)
    assert params["negative_prompt"] == DEFAULTS.negative_prompt and params["seed"] == 0


def raw(base, method, path, headers, body=b""):
    """A request with exactly these headers, which urllib would normalize."""
    connection = http.client.HTTPConnection(base.removeprefix("http://"))
    connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for name, value in headers.items():
        connection.putheader(name, value)
    connection.endheaders(body)
    response = connection.getresponse()
    return response.status, response.read()


def test_requests_from_web_pages_and_foreign_hosts_are_refused(server):
    _, base = server
    host = base.removeprefix("http://")
    assert raw(base, "GET", "/v1/health", {"Host": host})[0] == 200
    assert raw(base, "GET", "/v1/health", {"Host": host.replace("127.0.0.1", "localhost")})[0] == 200
    # DNS rebinding: a page on evil.example whose name now resolves to 127.0.0.1
    assert raw(base, "GET", "/v1/health", {"Host": "evil.example:80"})[0] == 403
    body = json.dumps({"prompt": "fox", "width": 16, "height": 16, "steps": 1}).encode()
    page = {"Host": host, "Origin": "https://evil.example", "Content-Length": str(len(body))}
    assert raw(base, "POST", "/v1/images", page, body)[0] == 403
    assert raw(base, "DELETE", "/v1/jobs/1", {"Host": host, "Origin": "null"})[0] == 403
    assert [host_name(h) for h in ("[::1]:8765", "localhost", "127.0.0.1:1")] == [
        "::1",
        "localhost",
        "127.0.0.1",
    ]


def test_invalid_content_length_is_rejected(server):
    _, base = server
    host = base.removeprefix("http://")
    for length in ("-1", "many"):
        assert raw(base, "POST", "/v1/images", {"Host": host, "Content-Length": length})[0] == 400


def test_png_round_trip_preserves_pixels_and_iris_metadata():
    from iris_metal.server import png

    image = Image.frombytes("RGB", (16, 16), bytes(range(256)) * 3)
    image.info["iris"] = '{"model":"turbo","seed":42}'
    with Image.open(io.BytesIO(png(image))) as decoded:
        assert decoded.tobytes() == image.tobytes()
        assert decoded.info["iris"] == image.info["iris"]


def test_generate_poll_and_fetch_png(server):
    _, base = server
    status, body = request(
        f"{base}/v1/images", "POST", {"prompt": "fox", "width": 32, "height": 48, "steps": 3}
    )
    assert status == 202
    job = wait_for(base, json.loads(body)["id"], "done")
    assert job["step"] == 3
    status, png = request(f"{base}/v1/jobs/{job['id']}/image")
    assert status == 200 and png.startswith(b"\x89PNG")


def test_cancel_running_job_and_report_failures(server):
    pipe, base = server
    pipe.gate.clear()
    _, body = request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 50})
    job_id = json.loads(body)["id"]
    wait_for(base, job_id, "running")
    request(f"{base}/v1/jobs/{job_id}", "DELETE")
    pipe.gate.set()
    assert wait_for(base, job_id, "cancelled")["step"] < 50

    _, body = request(
        f"{base}/v1/images", "POST", {"prompt": "explode", "width": 16, "height": 16, "steps": 1}
    )
    assert "boom" in wait_for(base, json.loads(body)["id"], "failed")["error"]


def test_full_queue_is_rejected(server):
    pipe, base = server
    pipe.gate.clear()
    codes = [
        request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 1})[0]
        for _ in range(4)
    ]
    pipe.gate.set()
    assert codes[-1] == 429  # one running, two queued, the fourth refused


def test_depth_upload_switches_the_resident_model(server):
    pipe, base = server
    request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 1})
    buffer = io.BytesIO()
    Image.new("RGB", (20, 10)).save(buffer, format="JPEG")
    req = urllib.request.Request(f"{base}/v1/depth?max_side=512", data=buffer.getvalue(), method="POST")
    with urllib.request.urlopen(req) as response:
        job_id = json.loads(response.read())["id"]
    job = wait_for(base, job_id, "done")
    assert job["params"] == {"max_side": 512}
    assert not pipe.loaded  # the text-to-image model was released for the depth model
    _, health = request(f"{base}/v1/health")
    assert json.loads(health)["resident"] == "depth"
    _, depth_png = request(f"{base}/v1/jobs/{job_id}/image")
    assert Image.open(io.BytesIO(depth_png)).size == (20, 10)


def upload(base, path, size):
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    req = urllib.request.Request(f"{base}{path}", data=buffer.getvalue(), method="POST")
    try:
        with urllib.request.urlopen(req) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def test_task_inputs_are_bounded(server):
    _, base = server
    assert upload(base, "/v1/depth?max_side=0", (16, 16)) == 400  # 0 would mean native resolution
    assert upload(base, "/v1/depth?max_side=4096", (16, 16)) == 400
    assert upload(base, "/v1/upscale?budget=0", (1024, 1024)) == 400  # 16 MP out without the budget
    assert upload(base, "/v1/upscale?budget=0", (16, 16)) == 202
    assert upload(base, "/v1/upscale", (1, 1024)) == 400  # would become a 1024 x 1048576 work area
    assert upload(base, "/v1/upscale", (64, 256)) == 202  # 4:1, the widest native ratio


def test_queued_jobs_cancel_at_once_and_queries_are_ignored(server):
    pipe, base = server
    pipe.gate.clear()
    ids = [
        json.loads(
            request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 5})[1]
        )["id"]
        for _ in range(2)
    ]
    wait_for(base, ids[0], "running")
    request(f"{base}/v1/jobs/{ids[1]}", "DELETE")
    assert json.loads(request(f"{base}/v1/jobs/{ids[1]}")[1])["status"] == "cancelled"
    pipe.gate.set()
    wait_for(base, ids[0], "done")
    assert request(f"{base}/v1/health?verbose=1")[0] == 200
    status, png = request(f"{base}/v1/jobs/{ids[0]}/image?download=1")
    assert status == 200 and png.startswith(b"\x89PNG")


def test_unreadable_upload_is_rejected(server):
    _, base = server
    req = urllib.request.Request(f"{base}/v1/upscale", data=b"not an image", method="POST")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(req)
    assert error.value.code == 400


def test_cancelling_a_queued_job_frees_its_place(server):
    pipe, base = server
    pipe.gate.clear()
    body = {"prompt": "fox", "width": 16, "height": 16, "steps": 1}
    ids = [json.loads(request(f"{base}/v1/images", "POST", body)[1])["id"] for _ in range(3)]
    wait_for(base, ids[0], "running")  # one running, two queued: full
    assert request(f"{base}/v1/images", "POST", body)[0] == 429
    request(f"{base}/v1/jobs/{ids[2]}", "DELETE")
    assert json.loads(request(f"{base}/v1/health")[1])["queued"] == 1
    assert request(f"{base}/v1/images", "POST", body)[0] == 202
    pipe.gate.set()


def test_finished_jobs_release_their_inputs(server):
    pipe, base = server
    assert upload(base, "/v1/depth", (20, 10)) == 202
    wait_for(base, "1", "done")
    job = pipe.runner.jobs["1"]
    assert job.work is None and job.png is not None  # the decoded upload went with work


def test_malformed_requests_get_answers_not_dropped_connections(server):
    _, base = server
    host = base.removeprefix("http://")
    huge = b'{"prompt": "x", "cfg_scale": 1' + b"0" * 400 + b"}"
    assert raw(base, "POST", "/v1/images", {"Host": host, "Content-Length": str(len(huge))}, huge)[0] == 400
    assert upload(base, "/v1/upscale?budget=false", (16, 16)) == 202
    assert upload(base, "/v1/upscale?budget=no", (16, 16)) == 400
    assert raw(base, "POST", "/v1/elsewhere", {"Host": host, "Content-Length": "0"})[0] == 404
    assert request(f"{base}/v1/jobs/1/image", "DELETE")[0] == 404
    assert request(f"{base}/v1/jobs/1/other")[0] == 404
    assert request(f"{base}/v1/nothing")[0] == 404


def test_cross_site_browser_requests_are_refused(server):
    _, base = server
    host = base.removeprefix("http://")
    assert raw(base, "GET", "/v1/jobs/1/image", {"Host": host, "Sec-Fetch-Site": "cross-site"})[0] == 403
    assert raw(base, "GET", "/v1/health", {"Host": host, "Sec-Fetch-Site": "none"})[0] == 200


def test_upscale_reports_its_progress_in_tiles(server):
    pipe, base = server
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    req = urllib.request.Request(f"{base}/v1/upscale", data=buffer.getvalue(), method="POST")
    with urllib.request.urlopen(req) as response:
        job = json.loads(response.read())["id"]
    done = wait_for(base, job, "done")
    assert pipe.restorer.tiles_run == 3
    assert (done["step"], done["steps"]) == (3, 3)
    assert pipe.restorer.on_tile is None


def test_cancel_during_single_pass_discards_the_result(server):
    pipe, base = server
    started, finish = threading.Event(), threading.Event()

    def single_pass(job):
        started.set()
        assert finish.wait(5)
        return b"result"

    job = pipe.runner.submit("depth", {}, single_pass)
    assert started.wait(5)
    try:
        assert request(f"{base}/v1/jobs/{job.id}", "DELETE")[0] == 200
    finally:
        finish.set()
    wait_for(base, job.id, "cancelled")
    assert job.png is None and job.work is None
    assert request(f"{base}/v1/jobs/{job.id}/image")[0] == 409


def test_cancelled_queue_entries_do_not_accumulate(server):
    pipe, base = server
    pipe.gate.clear()
    body = {"prompt": "fox", "width": 16, "height": 16, "steps": 1}
    first = json.loads(request(f"{base}/v1/images", "POST", body)[1])["id"]
    wait_for(base, first, "running")
    try:
        for _ in range(50):
            job = pipe.runner.submit("image", {}, lambda job: b"unused")
            pipe.runner.cancel(job)
        assert not pipe.runner._pending
        assert pipe.runner.queued == 0
        assert len(pipe.runner.jobs) <= 34
    finally:
        pipe.gate.set()


def test_upload_intake_is_bounded_without_blocking_polling(server, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import iris_metal.server as api

    _, base = server
    entered, release = threading.Barrier(3), threading.Event()
    decode = api.decode_upload

    def blocked_decode(data):
        entered.wait(timeout=5)
        assert release.wait(5)
        return decode(data)

    monkeypatch.setattr(api, "decode_upload", blocked_decode)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(upload, base, "/v1/depth", (16, 16)) for _ in range(2)]
        try:
            entered.wait(timeout=5)
            assert upload(base, "/v1/depth", (16, 16)) == 429
            assert request(f"{base}/v1/health")[0] == 200
        finally:
            release.set()
        assert [future.result() for future in futures] == [202, 202]
    monkeypatch.setattr(api, "decode_upload", decode)
    assert upload(base, "/v1/depth", (16, 16)) == 202


def test_turbo_http_selects_model_and_reports_fixed_progress_and_metadata(server):
    pipe, base = server

    class Turbo(FakePipeline):
        model = "turbo"
        last_metadata = {"model": "turbo", "sampler": "deterministic-flow-euler"}

        def __call__(self, prompts, height, width, on_step, **kwargs):
            assert "steps" not in kwargs and "cfg_scale" not in kwargs and "negative_prompt" not in kwargs
            self.loaded = True
            return super().__call__(prompts, height, width, 4, on_step, **kwargs)

    turbo = Turbo()
    pipe.runner.models._load_generation = lambda model: turbo
    status, body = request(f"{base}/v1/images", "POST", {"prompt": "cat", "model": "turbo", "steps": 4})
    assert status == 400
    status, body = request(
        f"{base}/v1/images", "POST", {"prompt": "cat", "model": "turbo", "width": 16, "height": 16}
    )
    assert status == 202
    done = wait_for(base, json.loads(body)["id"], "done")
    assert (done["step"], done["steps"]) == (4, 4)
    assert done["metadata"] == turbo.last_metadata
    _, body = request(f"{base}/v1/health")
    assert json.loads(body)["loaded_model"] == "turbo"
    assert not pipe.loaded
    request(f"{base}/v1/images", "POST", {"prompt": "cat", "steps": 1, "width": 16, "height": 16})
    wait_for(base, "2", "done")
    assert pipe.runner.models.pipe is pipe
    assert not turbo.loaded


def test_turbo_load_error_does_not_poison_original_queue(server):
    pipe, base = server

    def fail(model):
        raise FileNotFoundError("Turbo checkpoint missing")

    pipe.runner.models._load_generation = fail
    status, body = request(
        f"{base}/v1/images", "POST", {"prompt": "cat", "model": "turbo", "width": 16, "height": 16}
    )
    assert status == 202
    failed = wait_for(base, json.loads(body)["id"], "failed")
    assert "Turbo checkpoint missing" in failed["error"]
    status, body = request(
        f"{base}/v1/images", "POST", {"prompt": "cat", "steps": 1, "width": 16, "height": 16}
    )
    assert status == 202
    assert wait_for(base, json.loads(body)["id"], "done")["error"] is None


def test_remote_original_omitted_controls_use_checkpoint_defaults_on_cold_and_warm(server):
    pipe, base = server
    custom = SimpleNamespace(steps=2, cfg_scale=5.0, negative_prompt="custom-negative")
    pipe.cfg.sample = custom
    seen = []

    class Custom(FakePipeline):
        def __init__(self):
            super().__init__()
            self.cfg.sample = custom

        def __call__(self, prompts, height, width, steps, on_step, **kwargs):
            seen.append((steps, kwargs["cfg_scale"], kwargs["negative_prompt"]))
            return super().__call__(prompts, height, width, steps, on_step, **kwargs)

    models = pipe.runner.models
    models.pipe = None
    models._generation.clear()
    models._load_generation = lambda model: Custom()
    jobs = []
    for _ in range(2):
        status, body = request(f"{base}/v1/images", "POST", {"prompt": "cat", "width": 16, "height": 16})
        assert status == 202
        jobs.append(wait_for(base, json.loads(body)["id"], "done"))
    assert seen == [(2, 5.0, "custom-negative"), (2, 5.0, "custom-negative")]
    assert all(j["params"]["steps"] == 2 and j["params"]["cfg_scale"] == 5.0 for j in jobs)


def test_status_long_poll_wakes_on_progress_and_is_bounded(server):
    pipe, base = server
    pipe.gate.clear()
    _, body = request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 2})
    job_id = json.loads(body)["id"]
    revision = wait_for(base, job_id, "running")["revision"]
    start = time.perf_counter()
    status, body = request(f"{base}/v1/jobs/{job_id}?after={revision}&wait=0.2")
    assert status == 200 and json.loads(body)["revision"] == revision
    assert time.perf_counter() - start >= 0.2  # nothing changed: waited the full bound
    stale = json.loads(request(f"{base}/v1/jobs/{job_id}?after={revision - 1}&wait=5")[1])
    assert stale["revision"] == revision  # already different: at once

    answers = []
    poll = threading.Thread(
        target=lambda: answers.append(request(f"{base}/v1/jobs/{job_id}?after={revision}&wait=5"))
    )
    poll.start()
    time.sleep(0.1)
    woken = time.perf_counter()
    pipe.gate.set()
    poll.join(5)
    assert time.perf_counter() - woken < 1
    summary = json.loads(answers[0][1])
    assert summary["revision"] > revision and summary["step"] >= 1
    done = wait_for(base, job_id, "done")
    start = time.perf_counter()
    assert (
        json.loads(request(f"{base}/v1/jobs/{job_id}?after={done['revision']}&wait=5")[1])["status"] == "done"
    )
    assert time.perf_counter() - start < 1  # finished jobs answer at once


def test_status_long_poll_wakes_on_queued_cancel_and_shutdown(server):
    pipe, base = server
    pipe.gate.clear()
    body = {"prompt": "fox", "width": 16, "height": 16, "steps": 1}
    first, second = (json.loads(request(f"{base}/v1/images", "POST", body)[1])["id"] for _ in range(2))
    revision = json.loads(request(f"{base}/v1/jobs/{second}")[1])["revision"]
    answers = []
    poll = threading.Thread(
        target=lambda: answers.append(request(f"{base}/v1/jobs/{second}?after={revision}&wait=5"))
    )
    poll.start()
    time.sleep(0.1)
    request(f"{base}/v1/jobs/{second}", "DELETE")
    poll.join(2)
    assert json.loads(answers[0][1])["status"] == "cancelled"

    job = pipe.runner.jobs[first]
    start = time.perf_counter()
    threading.Timer(0.1, pipe.runner.close).start()
    assert pipe.runner.wait(job, job.revision, 5)["id"] == first
    assert time.perf_counter() - start < 1
    pipe.gate.set()


@pytest.mark.parametrize(
    "query", ["after=-1&wait=1", "after=x&wait=1", "after=1&wait=nan", "after=1&wait=-2"]
)
def test_status_long_poll_rejects_invalid_parameters(server, query):
    pipe, base = server
    _, body = request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 1})
    assert request(f"{base}/v1/jobs/{json.loads(body)['id']}?{query}")[0] == 400


def test_status_long_poll_is_clamped_and_answers_at_once_when_overloaded(server):
    from iris_metal.server import MAX_JOB_WAIT_S, MAX_JOB_WAITERS, status_wait

    pipe, base = server
    assert status_wait({"after": "3", "wait": "5.0"}) == (3, 5.0)
    assert status_wait({"after": "3", "wait": "1e9"}) == (3, MAX_JOB_WAIT_S)
    assert status_wait({"after": "3"}) is None and status_wait({}) is None
    _, body = request(f"{base}/v1/images", "POST", {"prompt": "fox", "width": 16, "height": 16, "steps": 1})
    job = pipe.runner.jobs[json.loads(body)["id"]]
    wait_for(base, job.id, "done")
    runner = pipe.runner
    for _ in range(MAX_JOB_WAITERS):
        runner._waiters.acquire()
    try:
        start = time.perf_counter()
        job.status = "running"  # would otherwise wait
        assert runner.wait(job, job.revision, 5)["revision"] == job.revision
        assert time.perf_counter() - start < 1
    finally:
        job.status = "done"
        for _ in range(MAX_JOB_WAITERS):
            runner._waiters.release()


@pytest.mark.parametrize("loaded", [True, False])
def test_switching_to_a_task_releases_memory_once(monkeypatch, loaded):
    import iris_metal.server as server_module

    releases = []
    monkeypatch.setattr(server_module, "release_memory", lambda: releases.append("server"))

    class Pipe(FakePipeline):
        def unload(self):
            if self.loaded:
                releases.append("unload")
            self.loaded = False

    pipe = Pipe()
    pipe.loaded = loaded
    models = Models(pipe, load_task=lambda task: object())
    models.task("depth")
    assert releases == (["unload"] if loaded else ["server"])
    models.task("restoration")  # pipeline already unloaded
    assert releases[1:] == ["server"]
    models.task("restoration")
    assert len(releases) == 2

    def broken(task):
        raise RuntimeError("missing weights")

    models._load_task = broken
    with pytest.raises(RuntimeError):
        models.task("depth")
    assert models._task is None and releases[2:] == ["server"]


def test_cancel_during_preparation_stops_before_the_first_step():
    from iris_metal.server import text_to_image_job

    class SlowPreparation(FakePipeline):
        prepared = 0

        def __call__(self, prompts, height, width, steps, on_step, raise_if_cancelled=None, **kwargs):
            for _ in range(500):  # stands in for streamed layers and tensors
                raise_if_cancelled()
                self.prepared += 1
                time.sleep(0.01)
            return super().__call__(prompts, height, width, steps, on_step, **kwargs)

    pipe = SlowPreparation()
    runner = JobRunner(Models(pipe, load_task=lambda task: None), max_queued=2)
    params = validate({"prompt": "fox", "width": 16, "height": 16, "steps": 2}, DEFAULTS)
    job = runner.submit("image", params, text_to_image_job(runner.models, params))
    while pipe.prepared < 3:
        time.sleep(0.01)
    cancelled_at = time.perf_counter()
    runner.cancel(job)
    deadline = time.perf_counter() + 5
    while job.status != "cancelled" and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert job.status == "cancelled" and job.step == 0
    assert time.perf_counter() - cancelled_at < 1
    runner.close()
    assert pipe.prepared < 500


@pytest.fixture
def empty_hub(tmp_path, monkeypatch):
    from iris_metal import cache

    monkeypatch.setattr(cache, "__file__", str(tmp_path / "src/iris_metal/cache.py"))
    monkeypatch.setattr(
        cache, "try_to_load_from_cache", lambda repo, name, revision: str(tmp_path / repo / revision / name)
    )
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda path: SimpleNamespace(free=100_000_000_000))
    return tmp_path


def test_model_catalog_and_dependency_ordered_download(server, empty_hub, monkeypatch):
    import huggingface_hub

    from iris_metal.turbo import TURBO_REVISION

    pipe, base = server
    calls = []

    def download(repo, revision, allow_patterns, tqdm_class):
        calls.append((repo, revision, allow_patterns))
        root = empty_hub / repo / revision
        root.mkdir(parents=True, exist_ok=True)
        if repo.startswith("Qwen/"):
            names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
            (root / "model.safetensors.index.json").write_text(
                '{"weight_map":{"weight":"model.safetensors"}}'
            )
        else:
            (root / "turbo").mkdir()
            names = allow_patterns
        with tqdm_class(unit="B", total=100) as progress:
            progress.update(100)
        for name in names:
            (root / name).write_text("data")
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    status, body = request(base + "/v1/models")
    assert status == 200 and not calls
    assert all(not m["ready"] for m in json.loads(body)["models"])
    status, body = request(base + "/v1/models/download", "POST", {"models": ["turbo", "qwen3_vl", "turbo"]})
    assert status == 202
    jid = json.loads(body)["id"]
    result = wait_for(base, jid, "done")
    assert result["kind"] == "download" and result["params"]["models"] == ["qwen3_vl", "turbo"]
    assert result["model_id"] == "turbo" and result["bytes_done"] == result["bytes_total"] == 12
    assert pipe.runner.jobs[jid].png is None and pipe.loaded
    assert request(base + f"/v1/jobs/{jid}/image")[0] == 409
    assert len(calls) == 2 and calls[0][0] == "Qwen/Qwen3-VL-4B-Instruct"
    assert calls[1] == (
        "speridlabs/iris-3b",
        TURBO_REVISION,
        ["turbo/config.yaml", "turbo/distill.yaml", "turbo/model.safetensors"],
    )
    models = json.loads(request(base + "/v1/models")[1])["models"]
    assert {m["id"] for m in models if m["ready"]} == {"qwen3_vl", "turbo"}
    _, body = request(base + "/v1/models/download", "POST", {"models": ["turbo"]})
    wait_for(base, json.loads(body)["id"], "done")
    assert len(calls) == 2


def test_model_download_progress_and_cancel(server, empty_hub, monkeypatch):
    import huggingface_hub

    pipe, base = server
    progress_seen = threading.Event()
    resume = threading.Event()

    def download(repo, revision, allow_patterns, tqdm_class):
        with tqdm_class(unit="B", total=1000) as progress:
            for _ in range(20):
                progress.update(10)
            progress_seen.set()
            resume.wait(5)
            progress.update(1)
            pytest.fail("download continued after cancellation")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    status, body = request(
        base + "/v1/models/download", "POST", {"models": ["turbo"], "include_dependencies": False}
    )
    assert status == 202
    jid = json.loads(body)["id"]
    try:
        assert progress_seen.wait(5)
        job = wait_for(base, jid, "running")
        assert job["phase"] == "downloading" and job["model_id"] == "turbo"
        assert 0 < job["bytes_done"] <= 200 and job["bytes_total"] == 1000
        assert job["revision"] < 10
        assert request(base + f"/v1/jobs/{jid}", "DELETE")[0] == 200
    finally:
        resume.set()
    assert wait_for(base, jid, "cancelled")["error"] is None
    assert pipe.runner.jobs[jid].png is None


def test_model_download_validates_and_checks_missing_capacity(server, empty_hub, monkeypatch):
    from iris_metal import cache

    pipe, base = server
    url = base + "/v1/models/download"
    for body in (
        [],
        {},
        {"models": []},
        {"models": "turbo"},
        {"models": [{}]},
        {"models": ["bogus"]},
        {"models": ["turbo"], "include_dependencies": 1},
    ):
        assert request(url, "POST", body)[0] == 400
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda path: SimpleNamespace(free=10_000_000_000))
    status, body = request(url, "POST", {"models": ["turbo", "turbo"]})
    assert (
        status == 400 and "14.85 GB" in json.loads(body)["error"] and "10.00 GB" in json.loads(body)["error"]
    )
    assert request(url, "POST", {"models": ["x" * 65536]})[0] == 413
    assert not pipe.runner.jobs


def test_unload_is_local_only_and_refuses_busy_or_full_queue(server):
    pipe, base = server
    url = base + "/v1/unload"
    host = base.removeprefix("http://")
    for headers in ({"Host": "foreign.example"}, {"Host": host, "Origin": "null"}):
        assert raw(base, "POST", "/v1/unload", headers)[0] == 403
    assert request(url, "POST", {"model": "turbo"})[0] == 400
    assert request(url, "POST", [])[0] == 400
    assert raw(base, "POST", "/v1/unload", {"Host": host, "Content-Length": "65537"})[0] == 413
    pipe.gate.clear()
    try:
        first = pipe.runner.submit("test", {}, lambda job: pipe.gate.wait(3) and b"ok")
        wait_for(base, first.id, "running")
        for _ in range(2):
            code, body = request(url, "POST")
            assert code == 409 and json.loads(body) == {"error": "engine is busy"}
            pipe.runner.submit("test", {}, lambda job: b"ok")
        assert request(url, "POST", {})[0] == 409
        assert pipe.loaded
    finally:
        pipe.gate.set()
    wait_for(base, "3", "done")
    for payload in (None, {}):
        code, body = request(url, "POST", payload)
        assert code == 200 and json.loads(body) == {"resident": None, "loaded_model": None}
        assert not pipe.loaded
    assert request(base + f"/v1/jobs/{first.id}/image")[1] == b"ok"
    pipe.runner.models.task("depth")
    assert request(url, "POST")[0] == 200
    assert pipe.runner.models.resident is None


def test_idle_unload_starts_after_last_job_and_releases_task(monkeypatch):
    import iris_metal.server as api

    released = threading.Event()
    started = threading.Event()
    finish = threading.Event()
    models = Models(None, lambda name: object())
    models.task("depth")
    monkeypatch.setattr(api, "release_memory", released.set)
    runner = JobRunner(models, 2, idle_unload=0.08)

    def work(job):
        started.set()
        finish.wait(2)
        return b"ok"

    try:
        runner.submit("test", {}, work)
        assert started.wait(2)
        assert not released.wait(0.12)
        finish.set()
        assert released.wait(2)
        assert models.resident is None
    finally:
        finish.set()
        runner.close()


def test_idle_unload_failure_keeps_worker_serving(monkeypatch, caplog):
    models = Models(FakePipeline(), None)
    failed = threading.Event()
    unload = models.unload_all

    def fail_once():
        if not failed.is_set():
            failed.set()
            raise RuntimeError("transient unload failure")
        unload()

    monkeypatch.setattr(models, "unload_all", fail_once)
    runner = JobRunner(models, 2, idle_unload=0.01)
    try:
        assert failed.wait(5)
        job = runner.submit("test", {}, lambda job: b"recovered")
        with runner.lock:
            assert runner.lock.wait_for(lambda: job.status == "done", 5)
        assert job.png == b"recovered" and runner.worker.is_alive()
        assert "transient unload failure" in caplog.text
    finally:
        runner.close()


def test_close_cancels_queue_and_joins_before_returning():
    import queue

    pipe = FakePipeline()
    started = threading.Event()
    runner = JobRunner(Models(pipe, lambda name: None), 2)

    def work(job):
        started.set()
        assert job.cancel.wait(2)
        raise RuntimeError("cancel raced with failure")

    active = runner.submit("test", {}, work)
    assert started.wait(2)
    waiting = runner.submit("test", {}, lambda job: b"wrong")
    runner.close()
    for job in (active, waiting):
        assert job.summary()["status"] == "cancelled"
        assert job.error is None and job.work is None and job.png is None
    assert not runner.worker.is_alive() and not pipe.loaded
    with pytest.raises(queue.Full):
        runner.submit("test", {}, work)


def test_finished_jobs_bounded_without_further_submission(server, monkeypatch):
    import iris_metal.server as api

    pipe, base = server
    monkeypatch.setattr(api, "KEEP_FINISHED", 1)
    first = pipe.runner.submit("test", {}, lambda job: b"one")
    wait_for(base, first.id, "done")
    second = pipe.runner.submit("test", {}, lambda job: b"two")
    wait_for(base, second.id, "done")
    assert request(base + f"/v1/jobs/{first.id}")[0] == 404
    assert request(base + f"/v1/jobs/{second.id}/image")[1] == b"two"


def test_serve_releases_worker_on_bind_failure(server):
    from iris_metal.server import serve

    _, base = server
    pipe = FakePipeline()
    with pytest.raises(OSError):
        serve(Models(pipe, lambda name: None), port=int(base.rsplit(":", 1)[1]))
    assert not pipe.loaded


def test_parent_exit_shuts_down_server_and_unloads(monkeypatch):
    import iris_metal.server as api

    pipe = FakePipeline()
    checked = []

    def gone(pid, signal):
        checked.append((pid, signal))
        raise ProcessLookupError

    monkeypatch.setenv("IRIS_PARENT_PID", "7777")
    monkeypatch.setattr(api.os, "kill", gone)
    monkeypatch.setattr(api.os, "getppid", lambda: 42)
    thread = threading.Thread(
        target=api.serve, args=(Models(pipe, lambda name: None), "127.0.0.1", 0), daemon=True
    )
    thread.start()
    thread.join(4)
    assert not thread.is_alive() and checked == [(7777, 0)]
    assert not pipe.loaded


def test_model_sizes_include_only_required_files_and_unique_indexed_shards(empty_hub):
    from iris_metal.cache import QWEN_REPO, QWEN_REVISION, inspect_models

    local = empty_hub / "original"
    local.mkdir()
    (local / "config.yaml").write_bytes(b"x")
    (local / "model.safetensors").write_bytes(b"123")
    (local / "notes.txt").write_bytes(b"unrelated")
    qwen = empty_hub / QWEN_REPO / QWEN_REVISION
    qwen.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "shard", "extra.safetensors"):
        (qwen / name).write_bytes(b"xx")
    index = json.dumps({"weight_map": {"a": "shard", "b": "shard"}})
    (qwen / "model.safetensors.index.json").write_text(index)
    models = inspect_models(checkpoint=str(local))["models"]
    sizes = {model["id"]: model["installed_bytes"] for model in models}
    assert sizes["original"] == 4
    assert sizes["qwen3_vl"] == len(index) + 8
