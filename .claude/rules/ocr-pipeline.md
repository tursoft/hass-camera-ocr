---
paths:
  - "hass_camera_ocr/app/ocr_providers/**"
  - "hass_camera_ocr/app/processor.py"
  - "tests/addon/**"
---

# OCR pipeline (add-on)

## Provider contract

- Every entry in `PROVIDER_REGISTRY` is `run(roi_frame, camera, provider_config, preprocess_fn) -> ProviderResult`.
- `value` is a numeric string or `None`. `confidence` is 0–100. On failure return `value=None` with `error` set.
- `processor.extract_value` contains a provider's exceptions, but a provider should not rely on that.
- `extract_value` / `extract_from_frame` work on a copy of `camera.ocr_providers`. Never mutate a camera's config lists; that leaks into the saved `cameras.json`.
- `_select_best_result` prefers a value inside the camera's `min_value`/`max_value` over a higher-confidence value outside it. For the boiler, a range such as 20–90 is the cheapest guard against misreads.
- AI providers build results with `ai_providers/_common.make_result`. It parses the first number (comma decimals allowed). "none" or no number gives `value=None, confidence=0`.

## 7-segment recognizer (`ocr_providers/opencv_segments.py`)

It reads the boiler's LCD: dark digits on a backlit window, plus a "°C" glyph. Each rule below comes from a misread that a test now covers:

- `_binarize` normalizes polarity so the digits are the minority (white) pixels. That makes LCD (dark-on-light) and LED (light-on-dark) both work.
  - Do not add inverted copies on top. Inverted digit holes read as a confident "0".
- `_find_display_window` crops to the bright LCD window when the ROI includes some of the black bezel.
  - Components touching the image border are dropped. An ROI-edge sliver otherwise reads as "1".
- Digits must be at least 70% of the tallest digit's height. That keeps "°C" out ("58°C" was read as "580").
- A "1" is found by its width relative to the median digit width. A narrow "1" used to be dropped ("18" → "8").
- A decimal point is accepted only on the baseline and only between two digits. Noise used to give "7.8".
- `_run_opencv_segments` runs the recognizer on the auto/threshold/invert variants and takes the majority. Ties go to the higher confidence. This fixed blurred and JPEG-compressed frames.
- `processor.preprocess_image` pads with `BORDER_REPLICATE`.
  - Constant white padding hid light-on-dark digits.
  - Median-edge padding created an ROI-edge sliver.

## Verifying changes

- `tests/addon/test_opencv_segments.py`: unit cases for single digits, temperatures, gapped segments, decimals, °C, and both polarities.
- `tests/addon/test_processor.py::TestBoilerRobustness`: 76 temperatures × 7 conditions on a synthetic boiler frame. The conditions are noise, 3×3 and 5×5 blur, JPEG q40, ROI drifting into the bezel, ROI shifted, and ROI clipped. It must stay at zero misreads.
- `tests/addon/synthetic.py` renders the displays. `render_boiler_frame()` mimics the real camera: a 1192×630 frame with the LCD at ROI (578, 108, 86, 50).
- When real frames are available, put them in `tests/fixtures/` and add regression cases. Synthetic images do not cover glare, IR noise or LCD ghosting.
