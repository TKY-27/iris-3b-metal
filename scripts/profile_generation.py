"""Actual pipeline cold/warm generation, image evidence and physical memory."""

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

import torch

import iris_metal.pipeline as pipeline_module
from benchmark import (
    _CURRENT_FOOTPRINT,
    _INTERVAL_MAX_FOOTPRINT,
    environment,
    gpu_utilization,
    paging_counters,
    peak_footprint_gib,
    source_commit,
    swap_used_mb,
)
from iris_metal.pipeline import IrisPipeline
from iris_metal.turbo import png_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="A red fox sleeping in fresh snow, golden hour")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", default="1024", help="square pixels (e.g. 1024) or WIDTHxHEIGHT")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--changed-prompt", help="optional prompt for an additional warm changed-prompt run")
    parser.add_argument(
        "--compare-head", type=Path, help="pipeline.py to compare; reuses this engine, so not engine parity"
    )
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must include a cold and warm request (at least 2)")
    if "x" in str(args.size):
        w_str, h_str = str(args.size).split("x", 1)
        width, height = int(w_str), int(h_str)
    else:
        width = height = int(args.size)
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"output already exists: {args.out}")
    try:
        source_commit()
    except RuntimeError as exc:
        parser.error(str(exc))
    try:
        args.out.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output already exists: {args.out}")
    stages = []
    original_loader = pipeline_module.load_dit
    original_async_loader = getattr(pipeline_module, "begin_async_load_dit", None)
    original_encoder = pipeline_module.StreamingQwen3VLEncoder

    def timed_load(*args, **kwargs):
        start = time.perf_counter()
        model = original_loader(*args, **kwargs)
        torch.mps.synchronize()
        stages.append({"phase": "dit_load", "seconds": time.perf_counter() - start})
        return model

    timed_load._wraps_orig_load_dit = True

    if original_async_loader is not None:

        @contextlib.contextmanager
        def timed_async_load(*args, **kwargs):
            setup_start = time.perf_counter()
            with original_async_loader(*args, **kwargs) as finish:
                setup_seconds = time.perf_counter() - setup_start
                if finish is None:
                    yield None
                    return

                def timed_finish():
                    wait_start = time.perf_counter()
                    model = finish()
                    torch.mps.synchronize()
                    wait_seconds = time.perf_counter() - wait_start
                    stages.append(
                        {
                            "phase": "dit_load",
                            "seconds": setup_seconds + wait_seconds,
                            "overlapped": True,
                            "setup_seconds": setup_seconds,
                            "wait_seconds": wait_seconds,
                        }
                    )
                    return model

                yield timed_finish

        pipeline_module.begin_async_load_dit = timed_async_load

    class TimedEncoder(original_encoder):
        def __init__(self, *args, **kwargs):
            start = time.perf_counter()
            super().__init__(*args, **kwargs)
            stages.append({"phase": "qwen_tokenizer_setup", "seconds": time.perf_counter() - start})

        def encode(self, texts, *args, **kwargs):
            start = time.perf_counter()
            result = super().encode(texts, *args, **kwargs)
            torch.mps.synchronize()
            stages.append(
                {
                    "phase": "qwen_encode_including_streamed_layer_transfer",
                    "seconds": time.perf_counter() - start,
                }
            )
            return result

    pipeline_module.load_dit = timed_load
    pipeline_module.StreamingQwen3VLEncoder = TimedEncoder
    results = {
        "environment": environment(),
        "background_gpu_before_percent": gpu_utilization(),
        "requests": [],
        "paging_before": paging_counters(),
        "swap_before_mb": swap_used_mb(),
    }
    start = time.perf_counter()
    pipe = IrisPipeline(args.checkpoint)
    results["init_seconds"] = time.perf_counter() - start
    peak_footprint_gib(_INTERVAL_MAX_FOOTPRINT)
    prompts = [args.prompt] * args.repeats + ([args.changed_prompt] if args.changed_prompt else [])
    for i, req_prompt in enumerate(prompts):
        callbacks = []
        start = time.perf_counter()
        image = pipe(
            [req_prompt],
            height=height,
            width=width,
            steps=args.steps,
            seed=args.seed,
            on_step=lambda step, total, callbacks=callbacks, start=start: callbacks.append(
                (step, total, time.perf_counter() - start)
            ),
        )[0]
        seconds = time.perf_counter() - start
        if i == 0:
            first_prompt_image = image
        target = args.out / f"request-{i}.png"
        image.save(target, pnginfo=png_info(image))
        results["requests"].append(
            {
                "kind": "cold" if i == 0 else ("changed_prompt" if i >= args.repeats else "warm_repeat"),
                "seconds": seconds,
                "steps": callbacks,
                "physical_peak_gib": peak_footprint_gib(_INTERVAL_MAX_FOOTPRINT),
                "physical_current_gib": peak_footprint_gib(_CURRENT_FOOTPRINT),
                "allocated_bytes": torch.mps.current_allocated_memory(),
                "driver_bytes": torch.mps.driver_allocated_memory(),
                "png_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            }
        )
    if args.compare_head:
        import importlib.util

        head_path = args.compare_head.resolve()
        head_sha256 = hashlib.sha256(head_path.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location("iris_head_pipeline", head_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        head = module.IrisPipeline(args.checkpoint)
        head._engine = pipe._engine
        head._encodings = pipe._encodings
        start = time.perf_counter()
        baseline = head([args.prompt], height=height, width=width, steps=args.steps, seed=args.seed)[0]
        results["head_comparison"] = {
            "pipeline_path": str(head_path),
            "pipeline_sha256": head_sha256,
            "seconds": time.perf_counter() - start,
            "pixels_bitwise_equal": baseline.tobytes() == first_prompt_image.tobytes(),
            "head_pixel_sha256": hashlib.sha256(baseline.tobytes()).hexdigest(),
        }
        baseline.save(args.out / "head-original.png")
        head.unload()
    pipe.unload()
    results["unloaded"] = {
        "loaded": pipe.loaded,
        "allocated_bytes": torch.mps.current_allocated_memory(),
        "driver_bytes": torch.mps.driver_allocated_memory(),
    }
    if args.reload:
        start = time.perf_counter()
        reloaded = pipe([args.prompt], height=height, width=width, steps=args.steps, seed=args.seed)[0]
        results["reload"] = {
            "seconds": time.perf_counter() - start,
            "pixels_bitwise_equal": reloaded.tobytes() == first_prompt_image.tobytes(),
        }
        reloaded.save(args.out / "reloaded.png", pnginfo=png_info(reloaded))
        pipe.unload()
        results["unloaded_after_reload"] = {
            "loaded": pipe.loaded,
            "allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_bytes": torch.mps.driver_allocated_memory(),
        }
    results["stages"] = stages
    results["metadata"] = pipe.last_metadata
    results["paging_after"] = paging_counters()
    results["swap_after_mb"] = swap_used_mb()
    results["background_gpu_after_percent"] = gpu_utilization()
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
