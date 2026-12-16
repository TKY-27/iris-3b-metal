import argparse
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from iris_metal import cli


@pytest.mark.parametrize("command", [[], ["serve"], ["depth"], ["upscale"], ["doctor"]])
def test_help_runs_without_loading_the_inference_runtime(command):
    code = """
import importlib.abc
import sys

class NoInference(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch":
            raise RuntimeError("help loaded the inference runtime")

sys.meta_path.insert(0, NoInference())
from iris_metal.cli import main
main(sys.argv[1:])
"""
    result = subprocess.run([sys.executable, "-c", code, *command, "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage: iris-metal" in result.stdout


@pytest.mark.parametrize(
    "control",
    [["--steps", "4"], ["--cfg-scale", "1"], ["--negative-prompt", ""], ["--attention", "bfloat16"]],
)
def test_turbo_rejects_sampling_overrides_before_loading(control, monkeypatch, capsys):
    def unexpected_load(*args):
        pytest.fail("Unsupported controls must not load weights")

    monkeypatch.setattr(cli, "resolve_checkpoint", unexpected_load)
    with pytest.raises(SystemExit) as error:
        cli.main(["fox", "--model", "turbo", *control])
    assert error.value.code == 2
    assert "sampling controls do not apply" in capsys.readouterr().err


def test_task_outputs_never_share_a_name():
    inputs = [
        Path("a/photo.jpg"),
        Path("b/photo.jpg"),
        Path("photo.png"),
        Path("c/Photo.HEIC"),
        Path("x.jpg"),
    ]
    targets = cli.task_outputs(inputs, Path("depth"), "_depth")
    assert [t.name for t in targets] == [
        "photo_depth.png",
        "photo-2_depth.png",
        "photo-3_depth.png",
        "Photo-4_depth.png",  # APFS compares names case-insensitively
        "x_depth.png",
    ]
    assert all(t.parent == Path("depth") for t in targets)


def test_task_outputs_do_not_collide_with_a_suffixed_input_stem():
    targets = cli.task_outputs(
        [Path("photo-2.jpg"), Path("photo.jpg"), Path("b/photo.jpg")], Path("o"), "_x4"
    )
    assert len({t.name.casefold() for t in targets}) == 3


def test_default_outputs_never_replace_an_earlier_image(tmp_path):
    (tmp_path / "iris.png").write_bytes(b"earlier")
    (tmp_path / "IRIS-3.png").write_bytes(b"earlier")
    names = [p.name for p in cli.output_paths(tmp_path / "iris.png", 3, overwrite=False)]
    assert names == ["iris-2.png", "iris-4.png", "iris-5.png"]


def test_output_planning_on_a_case_sensitive_volume_scans_once(tmp_path, monkeypatch):
    (tmp_path / "IRIS-3.png").touch()
    (tmp_path / "Iris-4.PNG").symlink_to(tmp_path / "missing")
    entries = cli.os.listdir(tmp_path)
    scans, probes = [], []

    def listdir(parent):
        scans.append(parent)
        return entries

    def exact_case(path):
        probes.append(path)
        return path.name in entries

    monkeypatch.setattr(cli.os, "listdir", listdir)
    monkeypatch.setattr(cli.os.path, "lexists", exact_case)
    paths = cli.output_paths(tmp_path / "iris.png", 100, overwrite=False)
    assert [p.name for p in paths] == ["iris.png", "iris-2.png", *(f"iris-{n}.png" for n in range(5, 103))]
    assert scans == [tmp_path]
    assert len(probes) <= 102


def test_case_variant_sidecar_created_during_generation_reserves_the_pair(tmp_path, monkeypatch):
    name = cli.task_name(tmp_path, "photo", "_depth")
    planned = cli.task_outputs([Path("photo.jpg")], tmp_path, "_depth", (".npy",))[0]
    (tmp_path / "PHOTO_DEPTH.NPY").symlink_to(tmp_path / "missing")
    monkeypatch.setattr(cli.os.path, "lexists", lambda p: p.name in cli.os.listdir(p.parent))
    saved = cli.save_new(planned, lambda f: f.write(b"new"), name, (".npy",))
    assert saved == name(2)
    assert not planned.exists()
    assert saved.read_bytes() == b"new"


def test_an_explicit_output_is_used_as_given(tmp_path):
    (tmp_path / "fox.png").write_bytes(b"earlier")
    assert cli.output_paths(tmp_path / "fox.png", 1, overwrite=True) == [tmp_path / "fox.png"]
    names = [p.name for p in cli.output_paths(tmp_path / "fox.png", 3, overwrite=True)]
    assert names == ["fox.png", "fox-2.png", "fox-3.png"]


def test_a_name_taken_while_generating_moves_to_the_next(tmp_path):
    planned = cli.output_paths(tmp_path / "iris.png", 1, overwrite=False)[0]
    planned.write_bytes(b"another run")  # took the name during the minutes of generation
    saved = cli.save_new(planned, lambda f: f.write(b"this run"), cli.numbered(tmp_path / "iris.png"))
    assert saved.name == "iris-2.png"
    assert planned.read_bytes() == b"another run"
    assert saved.read_bytes() == b"this run"


def test_a_dangling_symlink_takes_its_name(tmp_path):
    (tmp_path / "iris.png").symlink_to(tmp_path / "missing.png")
    saved = cli.save_new(tmp_path / "iris.png", lambda f: f.write(b"x"), cli.numbered(tmp_path / "iris.png"))
    assert saved.name == "iris-2.png"
    assert cli.output_paths(tmp_path / "iris.png", 1, overwrite=False)[0].name == "iris-3.png"


def test_task_outputs_skip_earlier_results_and_their_siblings(tmp_path):
    (tmp_path / "photo_depth.npy").write_bytes(b"earlier")  # its PNG was deleted; the array is kept
    (tmp_path / "photo-2_depth.png").write_bytes(b"earlier")
    targets = cli.task_outputs([Path("photo.jpg"), Path("b/photo.jpg")], tmp_path, "_depth", (".npy",))
    assert [t.name for t in targets] == ["photo-3_depth.png", "photo-4_depth.png"]


def test_outputs_in_formats_pillow_cannot_write_are_refused(tmp_path):
    parser = argparse.ArgumentParser()
    cli.check_output(parser, tmp_path / "fox.webp")
    for name in ("fox.psd", "fox.xbm", "fox"):
        with pytest.raises(SystemExit):
            cli.check_output(parser, tmp_path / name)


def test_unreadable_inputs_are_reported_before_any_model_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(cli, "load_task", lambda *a, **k: pytest.fail("the model must not load"))
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    good = tmp_path / "good.png"
    Image.new("RGB", (32, 16)).save(good)
    for command, path in (("depth", broken), ("restoration", broken), ("depth", tmp_path / "missing.png")):
        with pytest.raises(SystemExit):
            cli.task_main(command, [str(good), str(path)])
    thin = tmp_path / "thin.png"
    Image.new("RGB", (1, 64)).save(thin)
    with pytest.raises(SystemExit):
        cli.task_main("restoration", [str(thin)])


def test_bad_outputs_and_arguments_fail_before_generating(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        "iris_metal.pipeline.IrisPipeline", lambda *a, **k: pytest.fail("the model must not load")
    )
    for argv in (
        ["fox", "-o", str(tmp_path)],  # a directory
        ["fox", "-o", str(tmp_path / "out")],  # no image extension
        ["fox", "--steps", "0"],
        ["fox", "--cfg-scale", "nan"],
        ["fox", "--seed", str(2**64)],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)


def test_int_range():
    assert cli.int_range(1)("5") == 5
    for text in ("0", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.int_range(1)(text)
    with pytest.raises(argparse.ArgumentTypeError):
        cli.int_range(0, 10)("10")


def test_first_free_reserves_full_paths_and_sidecars(tmp_path):
    taken = {str(tmp_path / "result.npy").casefold()}
    name = cli.numbered(tmp_path / "RESULT.png")
    assert cli.first_free(name, taken, (".npy",)) == tmp_path / "RESULT-2.png"
    assert str(tmp_path / "result-2.npy").casefold() in taken
    assert cli.first_free(name, taken, (".npy",)) == tmp_path / "RESULT-3.png"


def test_doctor_reports_runtime_and_readiness_offline(monkeypatch, capsys):
    import json
    import platform

    from iris_metal import __version__, cache

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    report = {
        "free_bytes": 1234567890,
        "cache_dir": "/offline",
        "models": [
            {"title": "Turbo", "id": "turbo", "ready": False, "state": "installed", "requires": ["qwen3_vl"]}
        ],
    }
    monkeypatch.setattr(cache, "inspect_models", lambda: report)
    cli.main(["doctor", "--json"])
    assert json.loads(capsys.readouterr().out) == dict(
        report, python_version=platform.python_version(), engine_version=__version__, mps_available=False
    )
    cli.main(["doctor"])
    text = capsys.readouterr().out
    assert "MPS unavailable" in text and "/offline" in text and "needs qwen3_vl" in text


def test_depth_output_pair_is_not_published_on_array_failure(tmp_path, monkeypatch):
    import numpy as np

    source = tmp_path / "test.png"
    Image.new("RGB", (4, 4)).save(source)
    out = tmp_path / "out"
    out.mkdir()
    existing = out / "test_depth.npy"
    existing.write_bytes(b"old")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(cli, "load_task", lambda *a: lambda image, max_side: np.ones((4, 4)))

    def fail(path, data):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as fault:
        fault.setattr(np, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            cli.task_main("depth", [str(source), "--out", str(out)])
    assert list(out.iterdir()) == [existing]
    cli.task_main("depth", [str(source), "--out", str(out)])
    assert existing.read_bytes() == b"old"
    np.testing.assert_array_equal(np.load(out / "test-2_depth.npy"), np.ones((4, 4)))
    with Image.open(out / "test-2_depth.png") as preview:
        assert preview.size == (4, 4)


def test_serve_lifecycle_options(monkeypatch):
    from iris_metal import server

    calls = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(server, "serve", lambda *args: calls.append(args))
    monkeypatch.setenv("IRIS_PARENT_PID", "25")
    cli.serve_main([])
    cli.serve_main(["--idle-unload", "2.5", "--parent-pid", "50"])
    assert [args[-2:] for args in calls] == [(0, 25), (2.5, 50)]
    for args in (["--idle-unload", "-1"], ["--idle-unload", "nan"], ["--parent-pid", "0"]):
        with pytest.raises(SystemExit):
            cli.serve_main(args)
