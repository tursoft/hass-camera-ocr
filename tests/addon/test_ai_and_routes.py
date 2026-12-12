"""AI-provider answer parsing, AI service dispatch, and the add-on's REST API."""

from __future__ import annotations

import pytest

from models import CameraConfig, ExtractedValue
from ocr_providers.ai_providers._common import make_error, make_result
from services import ai_services
from services.ai_services import AIService


class TestMakeResult:
    @pytest.mark.parametrize(
        ("answer", "value"),
        [
            ("58", "58.0"),
            ("58.5", "58.5"),
            ("58°C", "58.0"),
            ("The display shows 58 °C.", "58.0"),
            ("1,5", "1.5"),  # comma decimal, common with non-English models / locales
            ("-3", "3.0"),
        ],
    )
    def test_parses_number(self, answer, value):
        result = make_result("ollama", answer)
        assert result.value == value
        assert result.raw_text == answer
        assert result.error is None

    @pytest.mark.parametrize("answer", ["none", "None", "NONE.", "", None, "no number visible"])
    def test_no_number(self, answer):
        result = make_result("ollama", answer)
        assert result.value is None
        assert result.confidence == 0

    def test_make_error(self):
        result = make_error("openai", ValueError("bad key"))
        assert (result.provider, result.value, result.error) == ("openai", None, "bad key")


class TestEnhanceOcrDispatch:
    def test_camera_provider_settings_are_used(self, monkeypatch):
        calls = []
        monkeypatch.setattr(ai_services, "call_ollama",
                            lambda img, task, url, model: calls.append((img, task, url, model)) or "58")
        cam = CameraConfig(name="Kombi", stream_url="", ai_provider="ollama", ai_enabled_for_ocr=True,
                           ai_api_url="http://ollama:11434", ai_model="qwen2.5vl")
        assert AIService.enhance_ocr("IMG", None, cam) == "58"
        assert calls == [("IMG", "ocr", "http://ollama:11434", "qwen2.5vl")]

    def test_disabled_returns_none(self, monkeypatch):
        monkeypatch.setattr(ai_services, "call_ollama", lambda *a: pytest.fail("must not be called"))
        cam = CameraConfig(name="Kombi", stream_url="", ai_provider="ollama", ai_enabled_for_ocr=False)
        assert AIService.enhance_ocr("IMG", None, cam) is None

    def test_provider_exception_returns_none(self, monkeypatch):
        def boom(*a):
            raise TimeoutError("slow")

        monkeypatch.setattr(ai_services, "call_openai", boom)
        cam = CameraConfig(name="Kombi", stream_url="", ai_provider="custom", ai_enabled_for_ocr=True)
        assert AIService.enhance_ocr("IMG", None, cam) is None


@pytest.fixture
def client():
    import server

    server.processor.cameras.clear()
    server.processor.values.clear()
    server.processor.history = {}
    yield server.app.test_client(), server.processor
    server.processor.cameras.clear()
    server.processor.values.clear()


class TestRestApi:
    def test_values_include_unit(self, client):
        http, proc = client
        proc.cameras["Kombi"] = CameraConfig(name="Kombi", stream_url="rtsp://x", unit="°C")
        proc.values["Kombi"] = ExtractedValue(camera_name="Kombi", value=58.0, raw_text="58", confidence=80,
                                              timestamp=1.0)
        data = http.get("/api/values").get_json()
        assert data["Kombi"]["value"] == 58.0
        assert data["Kombi"]["unit"] == "°C"

    def test_camera_list_masks_secrets(self, client):
        http, proc = client
        proc.cameras["Kombi"] = CameraConfig(
            name="Kombi", stream_url="rtsp://x", password="pw-secret", ai_api_key="sk-secret",
            provider_configs={"openai": {"api_key": "sk-provider"}},
        )
        body = http.get("/api/cameras").get_data(as_text=True)
        for secret in ("pw-secret", "sk-secret", "sk-provider"):
            assert secret not in body

    def test_history_for_camera(self, client):
        http, proc = client
        proc.history = {"Kombi": [{"value": 58.0, "timestamp": 1.0}]}
        assert http.get("/api/history/Kombi").get_json() == [{"value": 58.0, "timestamp": 1.0}]
        assert http.get("/api/history/Other").get_json() == []
