"""CameraProcessor: result selection, preprocessing, extraction and the boiler pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from synthetic import render_boiler_frame, render_display

import processor as processor_module
from models import ProviderResult


def _pr(provider, value, confidence, error=None):
    return ProviderResult(provider=provider, value=value, raw_text=value or "", confidence=confidence, error=error)


class TestRangeAndSelection:
    @pytest.mark.parametrize(
        ("value", "lo", "hi", "expected"),
        [
            ("58", 20, 90, True),
            ("20", 20, 90, True),
            ("90", 20, 90, True),
            ("580", 20, 90, False),
            ("6", 20, 90, False),
            ("58", None, 90, True),
            ("58", 60, None, False),
            ("-58", 20, 90, True),  # values are compared as absolute numbers
            (None, 20, 90, False),
            ("abc", 20, 90, False),
        ],
    )
    def test_is_value_in_range(self, processor, value, lo, hi, expected):
        assert processor._is_value_in_range(value, lo, hi) is expected

    def test_prefers_in_range_over_higher_confidence(self, processor, make_camera):
        cam = make_camera(min_value=20, max_value=90)
        results = [_pr("tesseract", "580", 95), _pr("opencv-segments", "58", 70)]
        best, provider = processor._select_best_result(results, cam)
        assert (best.value, provider) == ("58", "opencv-segments")

    def test_highest_confidence_without_range(self, processor, make_camera):
        results = [_pr("tesseract", "58", 60), _pr("openai", "53", 90)]
        best, provider = processor._select_best_result(results, make_camera())
        assert (best.value, provider) == ("53", "openai")

    def test_falls_back_to_best_confidence_when_nothing_in_range(self, processor, make_camera):
        cam = make_camera(min_value=20, max_value=90)
        results = [_pr("tesseract", "580", 60), _pr("opencv-segments", "6", 70)]
        best, _ = processor._select_best_result(results, cam)
        assert best.value == "6"

    def test_zero_confidence_value_still_selected(self, processor, make_camera):
        results = [_pr("tesseract", None, 0, "fail"), _pr("easyocr", "58", 0)]
        best, provider = processor._select_best_result(results, make_camera())
        assert (best.value, provider) == ("58", "easyocr")

    def test_no_results(self, processor):
        assert processor._select_best_result([], None) == (None, "none")


class TestPreprocess:
    @pytest.mark.parametrize("method", ["none", "auto", "threshold", "adaptive", "invert"])
    def test_returns_upscaled_single_channel_uint8(self, processor, method):
        img = cv2.cvtColor(render_display("58", fg=30, bg=200), cv2.COLOR_GRAY2BGR)
        out = processor.preprocess_image(img, method)
        assert out.dtype == np.uint8
        assert out.ndim == 2
        assert out.shape[0] > img.shape[0]
        assert out.shape[1] > img.shape[1]

    def test_padding_matches_background_for_dark_images(self, processor):
        """Padding must not draw a white frame around a dark display (it hides the digits)."""
        out = processor.preprocess_image(render_display("58", fg=255, bg=0), "none")
        corners = [out[0, 0], out[0, -1], out[-1, 0], out[-1, -1]]
        assert max(corners) < 64


class TestExtractValue:
    def test_uses_registry_crops_roi_and_rounds(self, processor, make_camera, monkeypatch):
        seen = {}

        def fake_provider(roi_frame, camera, provider_config, preprocess_fn):
            seen["shape"] = roi_frame.shape
            return _pr("fake", "57.666", 80)

        monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, "fake", fake_provider)
        cam = make_camera(ocr_providers=["fake"], roi_x=10, roi_y=20, roi_width=30, roi_height=15)
        result = processor.extract_value(cam, np.zeros((100, 200, 3), np.uint8))

        assert seen["shape"] == (15, 30, 3)
        assert result.value == 57.67
        assert result.selected_provider == "fake"
        assert (result.roi_x, result.roi_y, result.roi_width, result.roi_height) == (10, 20, 30, 15)

    def test_roi_is_clamped_to_frame(self, processor, make_camera, monkeypatch):
        shapes = []
        monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, "fake",
                            lambda roi, *_: shapes.append(roi.shape) or _pr("fake", "1", 50))
        cam = make_camera(ocr_providers=["fake"], roi_x=190, roi_y=90, roi_width=50, roi_height=50)
        processor.extract_value(cam, np.zeros((100, 200, 3), np.uint8))
        assert shapes == [(10, 10, 3)]

    def test_unknown_provider_becomes_error_result(self, processor, make_camera):
        result = processor.extract_value(make_camera(ocr_providers=["nope"]), np.zeros((50, 50, 3), np.uint8))
        assert result.value is None
        assert result.provider_results[0]["error"] == "Unknown provider: nope"

    def test_provider_exception_is_contained(self, processor, make_camera, monkeypatch):
        def boom(*_):
            raise RuntimeError("kaput")

        monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, "boom", boom)
        result = processor.extract_value(make_camera(ocr_providers=["boom"]), np.zeros((50, 50, 3), np.uint8))
        assert result.value is None
        assert result.provider_results[0]["error"] == "kaput"

    def test_ai_provider_added_without_mutating_camera_config(self, processor, make_camera, monkeypatch):
        calls = []
        for name in ("fake", "ollama"):
            monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, name,
                                lambda roi, cam, cfg, pre, n=name: calls.append(n) or _pr(n, "58", 50))
        cam = make_camera(ocr_providers=["fake"], ai_provider="ollama", ai_enabled_for_ocr=True)
        processor.extract_value(cam, np.zeros((50, 50, 3), np.uint8))
        processor.extract_value(cam, np.zeros((50, 50, 3), np.uint8))
        assert calls == ["fake", "ollama", "fake", "ollama"]
        assert cam.ocr_providers == ["fake"]


class TestSingleExtraction:
    def test_out_of_range_value_is_dropped_and_recorded(self, processor, make_camera, monkeypatch):
        monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, "fake", lambda *_: _pr("fake", "580", 90))
        cam = make_camera(ocr_providers=["fake"], min_value=20, max_value=90)
        result = processor._process_single_extraction(cam, np.zeros((50, 50, 3), np.uint8))

        assert result.value is None
        assert "out of expected range" in result.error
        assert processor.values["Kombi"] is result
        assert processor.history["Kombi"][-1]["value"] is None

    def test_history_is_capped(self, processor, make_camera, monkeypatch):
        monkeypatch.setitem(processor_module.PROVIDER_REGISTRY, "fake", lambda *_: _pr("fake", "58", 90))
        cam = make_camera(ocr_providers=["fake"])
        frame = np.zeros((50, 50, 3), np.uint8)
        for i in range(processor.MAX_HISTORY + 5):
            monkeypatch.setattr(processor_module.time, "time", lambda i=i: 1_700_000_000.0 + i)
            processor._process_single_extraction(cam, frame)
        assert len(processor.history["Kombi"]) == processor.MAX_HISTORY


class TestBoilerPipeline:
    """End to end on a synthetic IR frame shaped like the user's Baymak boiler camera."""

    @pytest.mark.parametrize("temperature", ["35", "47", "58", "61", "70", "80"])
    def test_reads_lcd_temperature_with_opencv_segments(self, processor, make_camera, temperature):
        frame, roi = render_boiler_frame(temperature)
        cam = make_camera(unit="°C", ocr_providers=["opencv-segments"], min_value=20, max_value=90,
                          roi_x=roi["x"], roi_y=roi["y"], roi_width=roi["width"], roi_height=roi["height"])
        result = processor.extract_value(cam, frame)
        assert result.value == float(temperature), result.raw_text
        assert result.selected_provider == "opencv-segments"


# Every 3rd flow temperature plus the values that used to break (1s, 0s, 6x/8x).
SWEEP = sorted({*range(20, 96, 3), 21, 28, 30, 41, 60, 61, 70, 71, 80, 81, 88, 90})

CONDITIONS = {
    "noise sigma 14": ({"noise": 14.0}, None, (0, 0, 0, 0)),
    "blur 3x3": ({}, lambda f: cv2.GaussianBlur(f, (3, 3), 0), (0, 0, 0, 0)),
    "blur 5x5": ({}, lambda f: cv2.GaussianBlur(f, (5, 5), 0), (0, 0, 0, 0)),
    "jpeg quality 40": ({}, lambda f: cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1),
                        (0, 0, 0, 0)),
    "ROI drawn 6px into the dark panel": ({}, None, (-6, -6, 12, 12)),
    "ROI shifted right 4px": ({}, None, (4, 0, 0, 0)),
    "ROI clips 3px on the left": ({}, None, (3, 0, -3, 0)),
}


class TestBoilerRobustness:
    """Real streams are noisy, compressed and the ROI is drawn by hand; none of that may change the reading."""

    @pytest.mark.parametrize("condition", list(CONDITIONS))
    def test_temperature_sweep(self, processor, make_camera, condition):
        frame_kwargs, transform, (dx, dy, dw, dh) = CONDITIONS[condition]
        misreads = []
        for temperature in SWEEP:
            frame, roi = render_boiler_frame(str(temperature), seed=temperature, **frame_kwargs)
            if transform:
                frame = transform(frame)
            cam = make_camera(unit="°C", ocr_providers=["opencv-segments"], min_value=20, max_value=95,
                              roi_x=roi["x"] + dx, roi_y=roi["y"] + dy,
                              roi_width=roi["width"] + dw, roi_height=roi["height"] + dh)
            result = processor.extract_value(cam, frame)
            if result.value != float(temperature):
                misreads.append((temperature, result.value, result.raw_text))
        assert misreads == []
