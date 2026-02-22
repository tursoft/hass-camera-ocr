"""Cloud OCR providers: google-vision, azure-ocr, aws-textract, mistral-ocr, gemini-flash, ocr-space, mindee."""

import re
import base64

import cv2

from config import logger
from models import ProviderResult
from services.ai_service import AIService


def run(roi_frame, camera, provider_config, preprocess_fn, provider_name='google-vision'):
    """Run a cloud OCR provider."""
    try:
        _, buffer = cv2.imencode('.jpg', roi_frame)
        image_base64 = base64.b64encode(buffer).decode('utf-8')

        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)

        if provider_name == 'google-vision':
            result = AIService._call_google_vision(image_base64, api_key)
        elif provider_name == 'azure-ocr':
            endpoint = config.get('endpoint', camera.ai_api_url)
            result = AIService._call_azure_ocr(image_base64, api_key, endpoint)
        elif provider_name == 'aws-textract':
            region = config.get('region', camera.ai_region)
            result = AIService._call_aws_textract(image_base64, api_key, region)
        elif provider_name == 'mistral-ocr':
            result = AIService._call_mistral_ocr(image_base64, api_key)
        elif provider_name == 'gemini-flash':
            model = config.get('model', '')
            result = AIService._call_gemini_flash(image_base64, api_key, model or None)
        elif provider_name == 'ocr-space':
            engine = config.get('engine', '2')
            result = AIService._call_ocr_space(image_base64, api_key, engine)
        elif provider_name == 'mindee':
            model = config.get('model', '')
            result = AIService._call_mindee(image_base64, api_key, model or None)
        else:
            return ProviderResult(provider=provider_name, value=None, raw_text='',
                                 confidence=0, error=f'Unknown cloud provider: {provider_name}')

        if result and result != 'none':
            # Extract numeric value - always positive
            numbers = re.findall(r'[-+]?\d*\.?\d+', result)
            value = str(abs(float(numbers[0]))) if numbers else None
            return ProviderResult(provider=provider_name, value=value, raw_text=result, confidence=85.0)
        else:
            return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error='No text extracted')

    except Exception as e:
        logger.error(f"Cloud provider {provider_name} error: {e}")
        return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error=str(e))


def run_google_vision(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'google-vision')

def run_azure_ocr(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'azure-ocr')

def run_aws_textract(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'aws-textract')

def run_mistral_ocr(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'mistral-ocr')

def run_gemini_flash(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'gemini-flash')

def run_ocr_space(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'ocr-space')

def run_mindee(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'mindee')
