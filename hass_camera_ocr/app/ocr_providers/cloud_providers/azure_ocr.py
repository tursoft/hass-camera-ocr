"""Azure Computer Vision OCR provider."""

from config import logger
from services.ai_services.azure_ocr_service import call_azure_ocr
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Azure Computer Vision OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        endpoint = config.get('endpoint', camera.ai_api_url)
        result = call_azure_ocr(image_base64, api_key, endpoint)
        return make_result('azure-ocr', result)
    except Exception as e:
        logger.error(f"Cloud provider azure-ocr error: {e}")
        return make_error('azure-ocr', e)
