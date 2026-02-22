"""Gemini Flash OCR provider."""

from config import logger
from services.ai_services.gemini_flash_service import call_gemini_flash
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Gemini Flash OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        model = config.get('model', '')
        result = call_gemini_flash(image_base64, api_key, model or None)
        return make_result('gemini-flash', result)
    except Exception as e:
        logger.error(f"Cloud provider gemini-flash error: {e}")
        return make_error('gemini-flash', e)
