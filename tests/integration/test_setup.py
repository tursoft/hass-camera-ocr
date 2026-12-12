"""The integration inside a real Home Assistant instance (pytest-homeassistant-custom-component).

Frame capture and OCR are mocked; these tests cover what HA sees: setup, the sensor's state and
metadata, polling on the configured interval, availability, the options flow and the services.
Tests that take the ``hass`` fixture are skipped when the HA pytest plugin is disabled (Windows).
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from aiohttp import web

from custom_components.hass_camera_ocr import DiscoveryView
from custom_components.hass_camera_ocr.camera_processor import FrameResult
from custom_components.hass_camera_ocr.const import (
    CONF_DECIMAL_PLACES,
    CONF_PREPROCESSING,
    CONF_ROI_HEIGHT,
    CONF_ROI_WIDTH,
    CONF_ROI_X,
    CONF_ROI_Y,
    CONF_SCAN_INTERVAL,
    DOMAIN,
    SERVICE_UPDATE_ROI,
)
from custom_components.hass_camera_ocr.ocr_engine import OCRResult

SENSOR_UNIQUE_ID = f"{DOMAIN}_kombi_temperature"
FRAME = np.zeros((630, 1192, 3), np.uint8)


def test_discovery_view_registers_with_aiohttp():
    """hass.http.register_view() calls view.register(); a plain class made async_setup crash."""
    app = web.Application()
    DiscoveryView(MagicMock()).register(MagicMock(), app, app.router)
    paths = {route.resource.canonical for route in app.router.routes()}
    assert "/api/hass_camera_ocr/discover" in paths


# --- Home Assistant harness -------------------------------------------------------------------


@pytest.fixture
def ha_stubs(hass):
    """Stand in for http/frontend: no web server and no hass_frontend package in tests."""
    hass.config.components.add("http")
    hass.config.components.add("frontend")
    hass.http = MagicMock()
    hass.http.async_register_static_paths = AsyncMock()
    return hass.http


@pytest.fixture
def ocr(ha_stubs):
    """Mock the camera and the OCR engine; the boiler shows 58 °C."""
    with (
        patch(
            "custom_components.hass_camera_ocr.sensor.CameraProcessor.capture_frame",
            return_value=FrameResult(frame=FRAME, success=True, timestamp=1_765_591_775.0),
        ) as capture,
        patch(
            "custom_components.hass_camera_ocr.sensor.OCREngine.extract_value",
            return_value=OCRResult(value=58.0, raw_text="58", confidence=91.0, success=True),
        ) as extract,
    ):
        yield capture, extract


async def _setup(hass, entry_data, options=None):
    from pytest_homeassistant_custom_component.common import MockConfigEntry

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Kombi - Temperature",
        unique_id=f"{DOMAIN}_kombi",
        data=entry_data,
        options=options or {},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _entity_id(hass) -> str:
    from homeassistant.helpers import entity_registry as er

    entity_id = er.async_get(hass).async_get_entity_id("sensor", DOMAIN, SENSOR_UNIQUE_ID)
    assert entity_id, "sensor was not registered"
    return entity_id


async def _tick(hass, seconds: float) -> None:
    from homeassistant.util import dt as dt_util
    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=seconds))
    await hass.async_block_till_done()


async def test_sensor_reports_boiler_temperature(hass, entry_data, ocr):
    _, extract = ocr
    await _setup(hass, entry_data)

    state = hass.states.get(_entity_id(hass))
    # First reading right after setup, not one scan interval later
    assert state.state == "58.0"
    assert state.attributes["unit_of_measurement"] == "°C"
    assert state.attributes["device_class"] == "temperature"
    assert state.attributes["state_class"] == "measurement"
    assert state.attributes["raw_text"] == "58"

    # Float ROI from the config flow reaches the engine as ints
    frame, preprocessing, roi = extract.call_args.args
    assert preprocessing == "auto"
    assert roi == (578, 108, 86, 50)
    assert all(type(v) is int for v in roi)


async def test_credentials_not_exposed_in_attributes(hass, entry_data, ocr):
    entry_data["stream_url"] = "rtsp://admin:S3cretPw@192.168.1.50:554/stream1"
    await _setup(hass, entry_data)

    attributes = hass.states.get(_entity_id(hass)).attributes
    assert "S3cretPw" not in str(attributes)
    assert attributes["stream_url"] == "rtsp://***@192.168.1.50:554/stream1"


async def test_configured_scan_interval_is_used(hass, entry_data, ocr):
    _, extract = ocr
    await _setup(hass, entry_data)  # scan_interval = 10 s
    entity_id = _entity_id(hass)
    extract.reset_mock()

    await _tick(hass, 5)
    assert extract.call_count == 0

    extract.return_value = OCRResult(value=61.0, raw_text="61", confidence=90.0, success=True)
    await _tick(hass, 11)
    assert extract.call_count == 1
    assert hass.states.get(entity_id).state == "61.0"


async def test_capture_failure_makes_sensor_unavailable(hass, entry_data, ocr):
    capture, _ = ocr
    await _setup(hass, entry_data)
    entity_id = _entity_id(hass)

    capture.return_value = FrameResult(frame=None, success=False, error="Failed to open video stream")
    await _tick(hass, 11)
    assert hass.states.get(entity_id).state == "unavailable"

    capture.return_value = FrameResult(frame=FRAME, success=True, timestamp=1_765_591_800.0)
    await _tick(hass, 22)
    assert hass.states.get(entity_id).state == "58.0"


async def test_unreadable_display_keeps_last_value(hass, entry_data, ocr):
    _, extract = ocr
    await _setup(hass, entry_data)
    entity_id = _entity_id(hass)

    extract.return_value = OCRResult(value=None, raw_text="", confidence=0, success=False, error="x")
    await _tick(hass, 11)
    assert hass.states.get(entity_id).state == "58.0"


async def test_options_flow_updates_and_reloads(hass, entry_data, ocr):
    from homeassistant.data_entry_flow import FlowResultType

    _, extract = ocr
    entry = await _setup(hass, entry_data)

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM

    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={
            CONF_SCAN_INTERVAL: 20,
            CONF_ROI_X: 570,
            CONF_ROI_Y: 100,
            CONF_ROI_WIDTH: 100,
            CONF_ROI_HEIGHT: 60,
            CONF_PREPROCESSING: "threshold",
            CONF_DECIMAL_PLACES: 0,
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    # The update listener reloaded the entry; the new options are in effect
    _, preprocessing, roi = extract.call_args.args
    assert roi == (570, 100, 100, 60)
    assert preprocessing == "threshold"
    assert hass.states.get(_entity_id(hass)).attributes["scan_interval"] == 20


async def test_update_roi_service_is_persisted(hass, entry_data, ocr):
    _, extract = ocr
    entry = await _setup(hass, entry_data)

    await hass.services.async_call(
        DOMAIN,
        SERVICE_UPDATE_ROI,
        {"entity_id": _entity_id(hass), CONF_ROI_X: 560, CONF_ROI_WIDTH: 120},
        blocking=True,
    )
    await hass.async_block_till_done()

    assert entry.options[CONF_ROI_X] == 560
    assert entry.options[CONF_ROI_WIDTH] == 120
    _, _, roi = extract.call_args.args
    assert roi == (560, 108, 120, 50)


async def test_unload_entry(hass, entry_data, ocr):
    entry = await _setup(hass, entry_data)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.entry_id not in hass.data[DOMAIN]


async def test_config_flow_creates_entry(hass, ocr):
    from homeassistant import config_entries
    from homeassistant.data_entry_flow import FlowResultType

    with patch(
        "custom_components.hass_camera_ocr.config_flow."
        "CameraDataExtractorConfigFlow._test_stream_connection",
        return_value=True,
    ):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": config_entries.SOURCE_USER}
        )
        assert result["step_id"] == "user"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {"camera_name": "Kombi", "stream_url": "rtsp://192.168.1.50:554/stream1",
             "username": "admin", "password": "S3cretPw"},
        )
        assert result["step_id"] == "extraction"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {"value_name": "Temperature", "unit_of_measurement": "°C",
             CONF_DECIMAL_PLACES: 1, CONF_SCAN_INTERVAL: 10, CONF_PREPROCESSING: "auto"},
        )
        assert result["step_id"] == "roi"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {CONF_ROI_X: 578, CONF_ROI_Y: 108, CONF_ROI_WIDTH: 86, CONF_ROI_HEIGHT: 50},
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Kombi - Temperature"
    assert hass.states.get(_entity_id(hass)).state == "58.0"


async def test_config_flow_cannot_connect(hass, ha_stubs):
    from homeassistant import config_entries

    with patch(
        "custom_components.hass_camera_ocr.config_flow."
        "CameraDataExtractorConfigFlow._test_stream_connection",
        return_value=False,
    ):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": config_entries.SOURCE_USER}
        )
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {"camera_name": "Kombi", "stream_url": "rtsp://192.168.1.99/none"},
        )
    assert result["errors"] == {"base": "cannot_connect"}
