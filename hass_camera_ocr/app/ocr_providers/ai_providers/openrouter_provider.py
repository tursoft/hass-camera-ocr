"""OpenRouter AI vision OCR provider."""

from config import logger
from services.ai_services.openrouter_service import call_openrouter
from ocr_providers.ai_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run OpenRouter OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        model = config.get('model', camera.ai_model)
        result = call_openrouter(image_base64, 'ocr', api_key, model)
        return make_result('openrouter', result)
    except Exception as e:
        logger.error(f"AI provider openrouter error: {e}")
        return make_error('openrouter', e)
