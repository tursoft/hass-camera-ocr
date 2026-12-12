"""Test setup for the add-on (``hass_camera_ocr/app``).

The add-on modules import each other as top-level modules (``from config import ...``)
and ``config.py`` creates its storage directories at import time. Storage is therefore
redirected to a throw-away directory *before* anything from the app is imported.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "hass_camera_ocr" / "app"

_TMP = Path(tempfile.mkdtemp(prefix="camocr-tests-"))
os.environ["CONFIG_PATH"] = str(_TMP / "config")
os.environ["DATA_PATH"] = str(_TMP / "data")
os.environ["OPTIONS_PATH"] = str(_TMP / "data" / "options.json")
os.environ.pop("SUPERVISOR_TOKEN", None)

for path in (str(APP_DIR), str(Path(__file__).parent)):
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture
def processor():
    """A CameraProcessor with empty history (the processing thread is never started)."""
    from processor import CameraProcessor

    proc = CameraProcessor()
    proc.history = {}
    return proc


@pytest.fixture
def make_camera():
    """Factory for CameraConfig with boiler-like defaults."""
    from models import CameraConfig

    def _make(**overrides):
        overrides.setdefault("name", "Kombi")
        overrides.setdefault("stream_url", "rtsp://192.168.1.50:554/stream1")
        return CameraConfig(**overrides)

    return _make
