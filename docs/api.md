# Using the engine

[Install the package](../README.md#get-started) and activate its virtual environment.

## Python

```python
import iris_metal.turbo
from iris_metal.cli import resolve_checkpoint
from iris_metal.pipeline import IrisPipeline

pipe = IrisPipeline(resolve_checkpoint("speridlabs/iris-3b", None))
image = pipe(["a red panda in a bamboo forest"], height=1024, width=1024, steps=20, seed=0)[0]
with open("panda.png", "xb") as output:
    image.save(output, format="PNG", pnginfo=iris_metal.turbo.png_info(image))
```

The example creates a new file and fails if it already exists. Reuse the pipeline to cache
prompt encodings. For Turbo, pass `model="turbo"` to `resolve_checkpoint` and omit `steps`,
`cfg_scale` and `negative_prompt` from the pipeline call.

## Local HTTP API

Start `iris-metal serve` in one terminal. Keep this unauthenticated service on
[loopback](../SECURITY.md). In a second terminal, check the available models and submit a job.

```sh
base=http://127.0.0.1:8765/v1
curl -fsS "$base/health"
curl -fsS "$base/images" -H 'Content-Type: application/json' \
  -d '{"model":"turbo","prompt":"a red fox","seed":0}'
```

Use the returned `id` below. Repeat the status request until `status` is `done`,
`failed` or `cancelled`. Only download the PNG for a completed job.

```sh
id=1  # replace with the returned id
curl -fsS "$base/jobs/$id"
# After status is done, choose a new output filename.
curl -fsS "$base/jobs/$id/image" -o fox.png
```

- Inspect offline model readiness and free disk space with `curl -fsS "$base/models"`, or from
  the command line with `iris-metal doctor --json`.
- Queue a cancellable weight download job with
  `curl -fsS "$base/models/download" -H 'Content-Type: application/json' -d '{"models":["turbo"]}'`
  and poll `/v1/jobs/<id>` for `phase`, `model_id`, `bytes_done` and `bytes_total`.
- To wait for a change, request `/v1/jobs/<id>?after=<revision>&wait=5` with the last
  reported revision. Health reports the maximum wait in seconds and generation `constraints`.
- Cancel a pending or running job with `curl -fsS -X DELETE "$base/jobs/$id"`.
- HTTP 429 means the queue or intake is busy. Retry later. HTTP 409 on an image request
  means no result is available.

For local exports, see `iris-metal serve --help` for `--checkpoint`, `--turbo-checkpoint`
and `--weights`. Text generation also needs the Qwen files cached before offline use.

### Depth and upscaling

Send the image file as the request body. Both endpoints return HTTP 202 with a job ID.

```sh
curl -fsS "$base/depth?max_side=1024" --data-binary @photo.jpg
curl -fsS "$base/upscale?budget=1&color_fix=1" --data-binary @photo.jpg
```

- `POST /v1/depth?max_side=1024` limits the longest side for depth processing
  (16–2048 pixels, default 1024). Brighter pixels in the 16-bit PNG are nearer.
- `POST /v1/upscale?budget=1&color_fix=1` downsizes large inputs before 4× restoration
  and corrects colors against the source. Both flags default to `1` and accept `0`, `1`,
  `false` or `true`. With `budget=0`, inputs are limited to 524,288 pixels.

### Model and server lifetime

`GET /v1/health` reports `supports_unload` and `idle_unload_seconds`. If
`supports_unload` is true, send `POST /v1/unload` with an empty body or `{}`.

```sh
curl -fsS -X POST "$base/unload"
```

An idle server releases the resident network and returns HTTP 200 with
`{"resident": null, "loaded_model": null}`. A queued or running job yields HTTP 409.
The next request loads the model again. Cached CPU prompt encodings survive unloading.

Use `iris-metal serve --idle-unload SECONDS --parent-pid PID` to release the model after
an idle interval and shut down the server when the specified process exits. Both options
are independent. An idle interval of `0` disables automatic unloading (the default).
`--parent-pid` defaults to `IRIS_PARENT_PID` when set.
