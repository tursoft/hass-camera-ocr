"""7-segment recogniser (``ocr_providers/opencv_segments.py``) and its provider wrapper."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from synthetic import render_display

from ocr_providers import _run_opencv_segments
from ocr_providers.opencv_segments import recognize_7segment_digits

ALL_DIGITS = list("0123456789")
# Boiler flow temperatures plus the cases that used to break: a lone "1", "1" next to
# other digits, and zeros.
TEMPERATURES = ["10", "18", "21", "35", "47", "58", "61", "70", "71", "80", "99", "100"]


def _bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class TestRecognizer:
    """``recognize_7segment_digits`` expects white segments on black."""

    @pytest.mark.parametrize("digit", ALL_DIGITS)
    def test_every_single_digit(self, digit):
        value, raw, conf = recognize_7segment_digits(render_display(digit))
        assert (value, raw) == (digit, digit)
        assert 0 < conf <= 100

    @pytest.mark.parametrize("text", TEMPERATURES)
    def test_multi_digit_values(self, text):
        value, raw, _ = recognize_7segment_digits(render_display(text))
        assert value == text
        assert raw == text

    @pytest.mark.parametrize("text", ["58", "61", "70", "18"])
    def test_gapped_segments(self, text):
        """LCD panels leave hairline gaps, so every segment is a separate blob."""
        value, _, _ = recognize_7segment_digits(render_display(text, thickness=12, gap=15))
        assert value == text

    @pytest.mark.parametrize("text", ["45.5", "1.5", "10.0"])
    def test_decimal_point(self, text):
        value, raw, _ = recognize_7segment_digits(render_display(text))
        assert value == text
        assert raw == text

    @pytest.mark.parametrize("text", ["58", "61", "70", "18"])
    def test_degree_celsius_suffix_is_not_read_as_digits(self, text):
        """The boiler shows "58 °C": the small raised ° and C must not become "580" or "58."."""
        value, raw, _ = recognize_7segment_digits(render_display(text, degree_c=True))
        assert value == text
        assert raw == text

    def test_blank_image_returns_nothing(self):
        assert recognize_7segment_digits(np.zeros((120, 200), np.uint8)) == (None, "", 0)

    def test_accepts_bgr_input(self):
        value, _, _ = recognize_7segment_digits(_bgr(render_display("47")))
        assert value == "47"


class TestProvider:
    """``_run_opencv_segments`` adds preprocessing and tries both polarities."""

    @pytest.mark.parametrize(
        ("label", "kwargs"),
        [
            ("lit segments on dark background (LED)", {"fg": 255, "bg": 0}),
            ("dark segments on bright backlight (LCD, like the boiler)", {"fg": 30, "bg": 200}),
        ],
    )
    @pytest.mark.parametrize("text", ["58", "61", "70"])
    def test_both_polarities(self, processor, make_camera, label, kwargs, text):
        camera = make_camera(ocr_providers=["opencv-segments"])
        result = _run_opencv_segments(_bgr(render_display(text, **kwargs)), camera, {},
                                      processor.preprocess_image)
        assert result.provider == "opencv-segments"
        assert result.value == text, label
        assert result.error is None

    @pytest.mark.parametrize("text", ["58", "61", "70", "47"])
    def test_small_low_resolution_display(self, processor, make_camera, text):
        """The boiler LCD is only ~90x50 px in a 1192x630 frame."""
        img = render_display(text, fg=30, bg=200)
        small = cv2.resize(img, (img.shape[1] * 50 // img.shape[0], 50), interpolation=cv2.INTER_AREA)
        result = _run_opencv_segments(_bgr(small), make_camera(), {}, processor.preprocess_image)
        assert result.value == text

    def test_no_digits_reports_error(self, processor, make_camera):
        result = _run_opencv_segments(np.full((60, 120, 3), 128, np.uint8), make_camera(), {},
                                      processor.preprocess_image)
        assert result.value is None
        assert result.error
