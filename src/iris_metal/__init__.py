"""Iris inference on Apple Silicon."""

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _detect_version() -> str:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
        if 'name = "iris-3b-metal"' in text and (match := re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)):
            return match[1]
    except OSError:
        pass
    try:
        return version("iris-3b-metal")
    except PackageNotFoundError:
        return "0+unknown"


__version__ = _detect_version()
