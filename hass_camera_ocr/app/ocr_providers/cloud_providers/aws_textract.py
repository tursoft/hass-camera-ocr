"""AWS Textract OCR provider."""

from config import logger
from services.ai_services.aws_textract_service import call_aws_textract
from ocr_providers.cloud_providers._common import encode_frame, make_result, make_error


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run AWS Textract OCR provider."""
    try:
        image_base64 = encode_frame(roi_frame)
        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        region = config.get('region', camera.ai_region)
        result = call_aws_textract(image_base64, api_key, region)
        return make_result('aws-textract', result)
    except Exception as e:
        logger.error(f"Cloud provider aws-textract error: {e}")
        return make_error('aws-textract', e)
