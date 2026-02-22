"""OCR.space OCR provider."""

from config import logger
from services.ai_services.ocr_space_service import call_ocr_space
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run OCR.space OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        engine = config.get('engine', '2')
        result = call_ocr_space(image_base64, api_key, engine)
        return make_result('ocr-space', result)
    except Exception as e:
        logger.error(f"Cloud provider ocr-space error: {e}")
        return make_error('ocr-space', e)
