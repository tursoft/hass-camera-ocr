# Testing

## Two suites with different dependencies

| Suite | Covers | Python | Requirements |
|---|---|---|---|
| `tests/addon` | add-on: OCR providers, processor, capture, HA push, Flask routes | 3.11 (add-on image) | `tests/requirements-addon.txt` |
| `tests/integration` | custom integration, inside a real HA core | 3.14 (HA 2026.10) | `tests/requirements-integration.txt` |

- `tests/conftest.py` skips a suite whose dependencies are not installed, so `pytest` works in either venv.
- `pytest.ini` uses `--import-mode=importlib`; the test directories have no `__init__.py`. It also sets `asyncio_mode = auto` for HA.
- `tests/addon/conftest.py` does three things before any add-on import:
  - points `CONFIG_PATH`/`DATA_PATH`/`OPTIONS_PATH` at a temp dir;
  - removes `SUPERVISOR_TOKEN`;
  - puts `hass_camera_ocr/app` on `sys.path`, because the add-on modules import each other as top-level `config`, `processor`, and so on.
- No tesseract binary is needed: tests mock `pytesseract`. Images are synthetic (`tests/addon/synthetic.py`).

## Commands

```bash
# add-on
uv venv .venv --python 3.11 && uv pip install -r tests/requirements-addon.txt   # uv pip finds ./.venv
.venv/Scripts/python -m pytest tests/addon                    # .venv/bin/python on Linux/macOS
.venv/Scripts/python -m pytest tests/addon -k "TestBoilerRobustness"

# integration (Linux/macOS)
pip install -r tests/requirements-integration.txt
pytest tests/integration
```

## Windows

`pytest-homeassistant-custom-component` does not run natively on Windows. It imports `fcntl`/`resource`, and its pytest-socket guard blocks the socketpair that asyncio's Windows event loop needs.

- `pytest tests/integration -p no:homeassistant` runs the pure tests and skips every test that takes the `hass` fixture.
- CI on Linux runs the full suite (`.github/workflows/build.yaml`).
- If the full suite must run locally, use WSL or a Linux container.

## CI

- The `test-addon` (Python 3.11) and `test-integration` (Python 3.14) jobs gate the multi-arch image build.
- The `lint` job runs `flake8 hass_camera_ocr/app --select=E9,F63,F7,F82`.
- When bumping `pytest-homeassistant-custom-component`, also bump the integration job's Python to the version that HA release requires.

## Manual checks before a release (real hardware)

- The add-on installs and its UI loads through ingress.
- You can add a camera; Live Preview captures frames; ROI selection lands where you draw.
- The boiler value is extracted and shows on the dashboard and in history; the HA sensor updates.
- Settings persist after an add-on restart and after a reinstall.
- Camera discovery finds the camera.
