"""Mindee OCR provider."""

from config import logger
from services.ai_services.mindee_service import call_mindee
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Mindee OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        model = config.get('model', '')
        result = call_mindee(image_base64, api_key, model or None)
        return make_result('mindee', result)
    except Exception as e:
        logger.error(f"Cloud provider mindee error: {e}")
        return make_error('mindee', e)
