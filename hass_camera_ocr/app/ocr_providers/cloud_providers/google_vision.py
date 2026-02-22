"""Google Cloud Vision OCR provider."""

from config import logger
from services.ai_services.google_vision_service import call_google_vision
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Google Vision OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        result = call_google_vision(image_base64, api_key)
        return make_result('google-vision', result)
    except Exception as e:
        logger.error(f"Cloud provider google-vision error: {e}")
        return make_error('google-vision', e)
