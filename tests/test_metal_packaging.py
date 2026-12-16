import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import iris_metal

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "apps/macos/package_release.sh"


def test_release_version_matches_engine_macos_app_and_latest_changelog_entry():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    assert version == iris_metal.__version__ == "1.0.0"
    latest = re.search(r"^## \[([^\]]+)\]", (ROOT / "CHANGELOG.md").read_text(), re.MULTILINE)
    assert latest and latest[1] == version
    project_yml = (ROOT / "apps/macos/project.yml").read_text()
    yml_versions = re.findall(r'^\s*MARKETING_VERSION:\s*"?([^"\s]+)"?\s*$', project_yml, re.MULTILINE)
    assert yml_versions == [version]
    pbxproj = (ROOT / "apps/macos/Iris.xcodeproj/project.pbxproj").read_text()
    pbx_versions = re.findall(r"^\s*MARKETING_VERSION\s*=\s*([^;\s]+)\s*;$", pbxproj, re.MULTILINE)
    assert pbx_versions == [version, version]


@pytest.mark.parametrize("python", ["3.11", "3.14"])
def test_macos_pins_satisfy_engine_dependencies(python):
    env = {
        "python_version": python,
        "python_full_version": f"{python}.0",
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "arm64",
    }

    def active(requirements):
        for line in requirements:
            if clean := line.partition("#")[0].strip():
                req = Requirement(clean)
                if req.marker is None or req.marker.evaluate(env):
                    yield req

    constraints = (ROOT / "apps/macos/engine-constraints.txt").read_text().splitlines()
    pins = {canonicalize_name(req.name): req for req in active(constraints)}
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for dep in active(project["dependencies"]):
        pin = pins.get(canonicalize_name(dep.name))
        assert pin is not None, f"missing engine constraint for {dep}"
        (spec,) = pin.specifier
        assert spec.operator == "==" and spec.version in dep.specifier, (pin, dep)


def package(tmp_path, mode, **overrides):
    env = {key: value for key, value in os.environ.items() if not key.startswith("IRIS_")}
    env.update(
        IRIS_RELEASE_VERSION="1.0.0",
        IRIS_RELEASE_BUILD="1",
        IRIS_RELEASE_OUTPUT=str(tmp_path / "new release"),
        **overrides,
    )
    return subprocess.run(
        ["bash", str(SCRIPT), "--mode", mode, "--dry-run"], env=env, capture_output=True, text=True
    )


def test_ad_hoc_dry_run_needs_no_apple_credentials_or_outputs(tmp_path):
    result = package(tmp_path, "ad-hoc")
    assert result.returncode == 0, result.stderr
    assert "ad-hoc" in result.stdout
    assert not (tmp_path / "new release").exists()


def test_developer_id_still_requires_its_credentials(tmp_path):
    result = package(tmp_path, "developer-id")
    assert result.returncode != 0
    assert "IRIS_DEVELOPER_ID" in result.stderr


@pytest.mark.parametrize("mode", ["ad-hoc", "invalid"])
def test_packager_refuses_existing_destinations_and_unknown_modes(tmp_path, mode):
    destination = tmp_path / "new release"
    destination.mkdir()
    sentinel = destination / "keep"
    sentinel.write_text("unchanged")
    result = package(tmp_path, mode)
    assert result.returncode != 0
    assert sentinel.read_text() == "unchanged"
