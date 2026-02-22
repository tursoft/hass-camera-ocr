"""Mistral OCR provider."""

from config import logger
from services.ai_services.mistral_ocr_service import call_mistral_ocr
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Mistral OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        result = call_mistral_ocr(image_base64, api_key)
        return make_result('mistral-ocr', result)
    except Exception as e:
        logger.error(f"Cloud provider mistral-ocr error: {e}")
        return make_error('mistral-ocr', e)
