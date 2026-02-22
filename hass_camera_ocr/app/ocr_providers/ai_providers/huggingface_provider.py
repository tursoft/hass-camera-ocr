"""Hugging Face Inference API OCR provider."""

from config import logger
from services.ai_services.huggingface_service import call_huggingface
from ocr_providers.ai_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Hugging Face OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        api_url = config.get('api_url', camera.ai_api_url)
        model = config.get('model', camera.ai_model)
        result = call_huggingface(image_base64, 'ocr', api_key, api_url, model)
        return make_result('huggingface', result)
    except Exception as e:
        logger.error(f"AI provider huggingface error: {e}")
        return make_error('huggingface', e)
