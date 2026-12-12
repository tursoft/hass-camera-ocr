"""Add-on -> Home Assistant state push (``services/ha_integration.py``)."""

from __future__ import annotations

import json

import pytest

from services import ha_integration
from services.ha_integration import HomeAssistantIntegration


class _Recorder:
    def __init__(self):
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        recorder = self

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"{}"

        recorder.last_timeout = timeout
        return _Resp()

    def payload(self, entity_id):
        for req in self.requests:
            if req.full_url.endswith(f"/states/{entity_id}"):
                return json.loads(req.data)
        raise AssertionError(f"no request for {entity_id}: {[r.full_url for r in self.requests]}")


@pytest.fixture
def urlopen(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr("urllib.request.urlopen", recorder)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "test-token")
    return recorder


def test_no_supervisor_token_skips(monkeypatch):
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    called = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: called.append(a))
    assert HomeAssistantIntegration.update_sensor("Kombi", 58.0, "58", 80) is False
    assert called == []


def test_pushes_value_text_and_confidence_entities(urlopen):
    assert HomeAssistantIntegration.update_sensor("Kombi", 58.0, "58", 79.6, unit="°C") is True

    urls = [r.full_url for r in urlopen.requests]
    assert urls == [
        "http://supervisor/core/api/states/sensor.camera_ocr_kombi_value",
        "http://supervisor/core/api/states/sensor.camera_ocr_kombi_text",
        "http://supervisor/core/api/states/sensor.camera_ocr_kombi_confidence",
    ]
    assert all(r.headers["Authorization"] == "Bearer test-token" for r in urlopen.requests)

    value = urlopen.payload("sensor.camera_ocr_kombi_value")
    assert value["state"] == "58.0"
    assert value["attributes"]["unit_of_measurement"] == "°C"
    assert value["attributes"]["confidence"] == 79.6
    assert urlopen.payload("sensor.camera_ocr_kombi_confidence")["state"] == "79.6"


@pytest.mark.parametrize(
    ("unit", "device_class"),
    [("°C", "temperature"), ("°F", "temperature"), ("bar", "pressure"), ("psi", "pressure"),
     ("V", "voltage"), ("W", "power"), ("A", "current")],
)
def test_value_entity_has_valid_device_and_state_class(urlopen, unit, device_class):
    """'measurement' is a state_class, not a device_class: HA needs both to graph and keep statistics."""
    HomeAssistantIntegration.update_sensor("Kombi", 58.0, "58", 80, unit=unit)
    attrs = urlopen.payload("sensor.camera_ocr_kombi_value")["attributes"]
    assert attrs["device_class"] == device_class
    assert attrs["state_class"] == "measurement"


def test_unknown_unit_has_no_device_class_but_is_still_a_measurement(urlopen):
    HomeAssistantIntegration.update_sensor("Kombi", 3.0, "3", 80, unit="rpm")
    attrs = urlopen.payload("sensor.camera_ocr_kombi_value")["attributes"]
    assert "device_class" not in attrs or attrs["device_class"] is None
    assert attrs["state_class"] == "measurement"


def test_failed_reading_reports_unknown(urlopen):
    HomeAssistantIntegration.update_sensor("Kombi", None, "", 0, unit="°C", error="No valid result")
    value = urlopen.payload("sensor.camera_ocr_kombi_value")
    assert value["state"] == "unknown"
    assert value["attributes"]["error"] == "No valid result"


def test_http_error_returns_false(monkeypatch):
    import urllib.error

    def fail(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setenv("SUPERVISOR_TOKEN", "t")
    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert HomeAssistantIntegration.update_sensor("Kombi", 58.0, "58", 80) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Kombi", "kombi"), ("Boiler Room #2", "boiler_room_2"), ("  -x-  ", "x")],
)
def test_sanitize_name(name, expected):
    assert ha_integration.HomeAssistantIntegration._sanitize_name(name) == expected
