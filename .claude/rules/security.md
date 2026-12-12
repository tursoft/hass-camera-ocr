# Secrets and logging

- **Stream URLs.** They may contain `user:password@`. Only log or display `redact_url(url)`:
  - add-on: `processor.redact_url`;
  - integration: `camera_processor.redact_url`.
  
  Capture code builds the authenticated URL internally and never returns it to callers. Tests check that credentials stay out of logs (`tests/addon/test_capture.py`) and out of state attributes (`tests/integration/test_setup.py`).
- **Camera list.** `GET /api/cameras` masks `password`, `ai_api_key` and each provider's `api_key`. A new secret field must be masked the same way, with a test in `tests/addon/test_ai_and_routes.py`.
- **Supervisor token.** It is read only from the `SUPERVISOR_TOKEN` environment variable and sent only to `http://supervisor/core/api`. Never log it or persist it.
- **API keys for cloud/AI providers.** They are stored in `/config/hass_camera_ocr/cameras.json`. Do not copy them into history entries, logs or error messages.
- **Known open issues** (not yet fixed):
  - `server.py` calls `CORS(app)` with every origin allowed;
  - the PTZ controller logs camera URLs.
