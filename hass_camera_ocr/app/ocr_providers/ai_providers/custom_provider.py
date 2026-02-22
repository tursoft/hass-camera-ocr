"""Custom OpenAI-compatible AI vision OCR provider."""

from config import logger
from services.ai_services import AIService
from ocr_providers.ai_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Custom API OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        result = AIService.enhance_ocr(image_base64, None, camera)
        return make_result('custom', result)
    except Exception as e:
        logger.error(f"AI provider custom error: {e}")
        return make_error('custom', e)
