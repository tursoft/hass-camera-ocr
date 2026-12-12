---
paths:
  - "custom_components/**"
  - "tests/integration/**"
---

# Home Assistant custom integration (`custom_components/hass_camera_ocr`)

Each rule below fixes a bug that made the integration fail in current Home Assistant (2026.10). `tests/integration/test_setup.py` covers them all.

## Setup and the options flow

- **Effective config.** It is `{**entry.data, **entry.options}`, used in both `__init__.async_setup_entry` and `sensor.async_setup_entry`.
  - The options flow writes to `entry.options`.
  - The update listener (`async_reload_entry`) reloads the entry so the new options take effect.
- **Do not assign `self.config_entry` in `OptionsFlow`.** It is a read-only property and the assignment raises an AttributeError. `async_get_options_flow` returns `CameraDataExtractorOptionsFlow()` with no arguments.
- **`NumberSelector` returns floats** (`578.0`). Cast to `int` before numpy slicing or `round(x, ndigits)`. See `as_int` in `sensor.py` and the int guards in `ocr_engine.py`.
- **HTTP views.** Every view passed to `hass.http.register_view()` must subclass `HomeAssistantView`. A plain class has no `register()` and breaks `async_setup`, so the integration does not load.
- **Manifest dependencies.** `manifest.json` lists the components the integration uses: `http` (views, static paths) and `frontend` (panel). Its `version` is bumped together with the add-on.

## Polling and the sensor entity

- The sensor sets `_attr_should_poll = False`. It schedules itself with `async_track_time_interval` using the entry's `scan_interval`; a platform-wide `SCAN_INTERVAL` would ignore the per-camera setting.
- It requests its first reading in `async_added_to_hass`.
- Do not use `update_before_add`. An RTSP capture can take seconds and would stall platform setup.
- Run all blocking work (OpenCV capture, pytesseract) through `hass.async_add_executor_job`.
- Capture failure makes the sensor `unavailable`. An unreadable display keeps the last value.
- State attributes are visible to every user and are stored by the recorder. Never put credentials in them: `stream_url` goes through `camera_processor.redact_url`.
- ROI changes from the `update_roi` and `use_template` services are saved to the entry options with `_persist_roi`. Saving reloads the entry, so the change survives a restart.

## Limits to keep in mind

- Home Assistant OS's core container has no `tesseract` binary, so this integration's OCR only works on installs that provide one.
- The add-on (`hass_camera_ocr/`) has its own, much stronger OCR pipeline. The two share no code.

## Tests

- `tests/integration/test_setup.py` uses `pytest-homeassistant-custom-component`. The `ha_stubs` fixture marks `http`/`frontend` as loaded and mocks `hass.http`; the test environment has no web server and no `hass_frontend` package.
- The `ocr` fixture mocks `CameraProcessor.capture_frame` and `OCREngine.extract_value`.
- Find the entity through the entity registry (unique_id `hass_camera_ocr_<camera>_<value>`); don't hard-code the entity_id.
- See `testing.md` for how to run this suite on Windows.
