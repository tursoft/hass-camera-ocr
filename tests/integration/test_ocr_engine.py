"""OCR engine and frame capture used by the HA integration (no Home Assistant instance needed)."""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.hass_camera_ocr import ocr_engine
from custom_components.hass_camera_ocr.camera_processor import CameraProcessor, redact_url
from custom_components.hass_camera_ocr.ocr_engine import OCREngine


@pytest.mark.parametrize(
    ("text", "expected"),
    [("58", 58.0), ("58.5", 58.5), ("1,5", 1.5), ("-12", -12.0), ("t=21.3C", 21.3), ("", None), ("abc", None)],
)
def test_parse_numeric_value(text, expected):
    assert OCREngine()._parse_numeric_value(text) == expected


@pytest.fixture
def fake_tesseract(monkeypatch):
    calls = {}

    def image_to_string(image, config=None):
        calls["shape"] = image.shape
        return calls.get("text", "58")

    def image_to_data(image, config=None, output_type=None):
        return {"conf": ["-1", "91", "87"]}

    monkeypatch.setattr(ocr_engine.pytesseract, "image_to_string", image_to_string)
    monkeypatch.setattr(ocr_engine.pytesseract, "image_to_data", image_to_data)
    return calls


def test_extract_value_rounds_and_averages_confidence(fake_tesseract):
    fake_tesseract["text"] = "57.666"
    result = OCREngine(decimal_places=1).extract_value(np.zeros((200, 300, 3), np.uint8), "none")
    assert result.success
    assert result.value == 57.7
    assert result.confidence == 89


def test_extract_value_crops_and_clamps_roi(fake_tesseract):
    OCREngine().extract_value(np.zeros((200, 300, 3), np.uint8), "none", roi=(250, 150, 200, 200))
    # 50x50 crop, then upscaled x2 because it is smaller than 100 px
    assert fake_tesseract["shape"] == (100, 100)


def test_float_settings_from_config_flow_work(fake_tesseract):
    """NumberSelector stores 578.0 / 1.0; slicing and round() need ints."""
    fake_tesseract["text"] = "57.666"
    result = OCREngine(decimal_places=1.0).extract_value(
        np.zeros((200, 300, 3), np.uint8), "none", roi=(250.0, 150.0, 200.0, 200.0)
    )
    assert result.success, result.error
    assert result.value == 57.7
    assert fake_tesseract["shape"] == (100, 100)


def test_unparseable_text_is_not_success(fake_tesseract):
    fake_tesseract["text"] = ""
    result = OCREngine().extract_value(np.zeros((50, 50, 3), np.uint8), "none")
    assert not result.success
    assert result.value is None


def test_missing_tesseract_binary_is_reported(monkeypatch):
    """Home Assistant OS ships no tesseract binary; the engine must fail cleanly, not crash."""
    def missing(*a, **k):
        raise ocr_engine.pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(ocr_engine.pytesseract, "image_to_string", missing)
    result = OCREngine().extract_value(np.zeros((50, 50, 3), np.uint8), "auto")
    assert not result.success
    assert result.error


@pytest.mark.parametrize(
    ("url", "user", "password", "expected"),
    [
        ("rtsp://10.0.0.5/s", "admin", "pw", "rtsp://admin:pw@10.0.0.5/s"),
        ("rtsp://10.0.0.5/s", None, None, "rtsp://10.0.0.5/s"),
        ("rtsp://a:b@10.0.0.5/s", "admin", "pw", "rtsp://a:b@10.0.0.5/s"),
    ],
)
def test_camera_processor_authenticated_url(url, user, password, expected):
    processor = CameraProcessor(url, user, password)
    assert processor._authenticated_url == expected
    assert processor.stream_url == redact_url(url)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("rtsp://admin:S3cretPw@10.0.0.5:554/s", "rtsp://***@10.0.0.5:554/s"),
        ("http://cam.local/snap.jpg", "http://cam.local/snap.jpg"),
        (None, ""),
    ],
)
def test_redact_url(url, expected):
    assert redact_url(url) == expected
