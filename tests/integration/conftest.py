"""Fixtures for the Home Assistant custom integration tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # makes ``custom_components.hass_camera_ocr`` importable

from custom_components.hass_camera_ocr.const import (  # noqa: E402
    CONF_CAMERA_NAME,
    CONF_DECIMAL_PLACES,
    CONF_PREPROCESSING,
    CONF_ROI_HEIGHT,
    CONF_ROI_WIDTH,
    CONF_ROI_X,
    CONF_ROI_Y,
    CONF_SCAN_INTERVAL,
    CONF_STREAM_URL,
    CONF_UNIT_OF_MEASUREMENT,
    CONF_VALUE_NAME,
)


HA_PLUGIN = "homeassistant"  # entry-point name of pytest-homeassistant-custom-component


def pytest_collection_modifyitems(config, items):
    """Skip tests that need a running Home Assistant when its pytest plugin is disabled.

    The plugin cannot run on Windows (fcntl/resource, socket guard); there the pure tests
    still run with ``-p no:homeassistant`` and the HA-harness tests run in Linux CI.
    """
    if config.pluginmanager.has_plugin(HA_PLUGIN):
        return
    skip = pytest.mark.skip(reason="needs pytest-homeassistant-custom-component (Linux CI)")
    for item in items:
        if "hass" in getattr(item, "fixturenames", ()):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(request):
    """Let Home Assistant load integrations from custom_components/."""
    if "hass" in request.fixturenames:
        request.getfixturevalue("enable_custom_integrations")


@pytest.fixture
def entry_data() -> dict:
    """Config entry data as the config flow stores it for the boiler camera.

    Numbers are floats because the flow's NumberSelectors return floats.
    """
    return {
        CONF_CAMERA_NAME: "Kombi",
        CONF_STREAM_URL: "rtsp://192.168.1.50:554/stream1",
        "username": "admin",
        "password": "S3cretPw",
        CONF_VALUE_NAME: "Temperature",
        CONF_UNIT_OF_MEASUREMENT: "°C",
        CONF_DECIMAL_PLACES: 1.0,
        CONF_SCAN_INTERVAL: 10.0,
        CONF_PREPROCESSING: "auto",
        CONF_ROI_X: 578.0,
        CONF_ROI_Y: 108.0,
        CONF_ROI_WIDTH: 86.0,
        CONF_ROI_HEIGHT: 50.0,
    }
