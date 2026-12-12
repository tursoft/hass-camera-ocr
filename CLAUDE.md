# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Camera OCR** reads a number from a device display that an IP camera watches and exposes it in Home Assistant.

- The main use case is the 7-segment temperature display of a combi boiler ("Kombi").
- Repository: https://github.com/tursoft/hass-camera-ocr

The repo ships **two independent implementations that share no code**:

| | Add-on: `hass_camera_ocr/` (main product) | Custom integration: `custom_components/hass_camera_ocr/` |
|---|---|---|
| Runs | Own container (Alpine 3.18, Python 3.11). Flask on :5000 behind nginx ingress on :8099, run by s6-overlay | Inside HA core (Python 3.14 for HA 2026.10) |
| OCR | Provider registry. Local: `opencv-segments`, tesseract, easyocr, paddleocr, ml. Cloud OCR. AI vision (OpenAI, Anthropic, Google, Ollama, …) | pytesseract only. HA OS core has no tesseract binary |
| Output to HA | Pushes `sensor.camera_ocr_<name>_value`, `_text` and `_confidence` through the Supervisor REST API. These are state-only: no unique_id, and they are gone after an HA restart until the next push | A real `SensorEntity` with unique_id, device, device_class and state_class |
| Configured in | The add-on web UI, saved to `/config/hass_camera_ocr/cameras.json` | Config flow + options flow |

## Add-on architecture (`hass_camera_ocr/app/`)

- **`server.py`**: thin entry point. Creates the Flask app and a `CameraProcessor`, calls `register_routes`.
- **`processor.py`**: `CameraProcessor`, the core.
  - Loads the cameras and runs the background `run_loop`.
  - Captures frames: RTSP through OpenCV/FFmpeg over TCP, HTTP snapshots through `requests`.
  - `preprocess_image`, then `extract_value`: runs every provider configured for the camera on the ROI crop.
  - `_select_best_result` prefers an in-range value over a higher-confidence one.
  - Writes history and pushes the result to HA.
- **`ocr_providers/`**: `PROVIDER_REGISTRY` maps a name to `run(roi_frame, camera, provider_config, preprocess_fn) -> ProviderResult`. `opencv_segments.py` is the 7-segment recognizer used for the boiler.
- **`services/`**:
  - `ai_services/`: vision-LLM and cloud OCR calls;
  - `ha_integration.py`: the Supervisor push;
  - template and view matchers, which re-find the ROI when the camera moves; ML.
- **`routes/`**: one module per area (cameras, values, capture, templates, views, discovery, AI, ML, PTZ, system, saved ROIs). The Web UI is the single page `templates/index.html`.
- **`models.py`**: dataclasses (`CameraConfig`, `ProviderResult`, `ExtractedValue`, …).
- **`config.py`**: paths (overridable through the `CONFIG_PATH`, `DATA_PATH` and `OPTIONS_PATH` env vars), feature flags and `VERSION`.
- Persistent data lives in `/config/hass_camera_ocr/`, so it survives an add-on reinstall.
- The modules import each other as top-level modules (`from config import …`). `hass_camera_ocr/app` is the import root.

## Commands

```bash
# Add-on tests (Python 3.11 like the image)
uv venv .venv --python 3.11 && uv pip install -r tests/requirements-addon.txt
.venv/Scripts/python -m pytest tests/addon                               # .venv/bin/python on Linux/macOS
.venv/Scripts/python -m pytest tests/addon/test_opencv_segments.py -k 58   # single test

# Integration tests (Python 3.14; the requirements pin Home Assistant). On Windows see .claude/rules/testing.md
pip install -r tests/requirements-integration.txt && pytest tests/integration

# Lint gate used by CI
flake8 hass_camera_ocr/app --count --select=E9,F63,F7,F82 --show-source --statistics
```

CI (`.github/workflows/build.yaml`) runs lint and both test suites. All three must pass before the multi-arch add-on images are built and pushed to `ghcr.io/tursoft/hass-camera-ocr-<arch>`.

## Rules

Claude Code loads `.claude/rules/*.md` automatically. The path-scoped ones load when you work on matching files.

- [.claude/rules/release.md](.claude/rules/release.md): **after every completed task**, do all of the following:
  - bump the patch version in its five places and write the changelog entry;
  - update and regenerate the diagrams;
  - commit and push.
- [.claude/rules/testing.md](.claude/rules/testing.md): test layout and fixtures, the Windows limits of the HA test harness, CI, and the manual release checks.
- [.claude/rules/ocr-pipeline.md](.claude/rules/ocr-pipeline.md): the provider contract and the 7-segment recognizer's invariants. Each one came from a misread that is now tested.
- [.claude/rules/ha-integration.md](.claude/rules/ha-integration.md): HA 2026 pitfalls in the custom integration (options flow, float selectors, polling, views, manifest).
- [.claude/rules/security.md](.claude/rules/security.md): credential redaction, secret masking, and the Supervisor token.

## Conventions

- **Web UI calls must use relative paths** (`api/...`, never `/api/...`). Ingress serves the UI under a token prefix, so absolute paths return 404.
- **RTSP**:
  - FFmpeg is in the image;
  - capture uses `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp` plus timeouts so a dead camera cannot hang the loop.
- **Docker**:
  - install `opencv-python-headless` through pip, not Alpine's `py3-opencv`;
  - map `/config:rw` and `/addon_config:rw`.
- **Camera discovery**: ONVIF multicast often fails inside Docker, so the port scanner is the fallback.
- **Owner's UI requirements**:
  - the Add Camera dialog toggles between full-URL and URL-builder modes, both parsing the other, and offers unit presets;
  - Live Preview has zoom up to 400%, 90° rotation, and ROI drawing exactly at the cursor;
  - the dashboard shows live values and the last 20 readings per camera.
