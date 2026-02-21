"""AI vision OCR providers: openai, anthropic, google, ollama, custom, huggingface, openrouter."""

import re
import base64

import cv2

from config import logger
from models import ProviderResult
from services.ai_service import AIService


def run(roi_frame, camera, provider_config, preprocess_fn, provider_name='openai'):
    """Run an AI vision OCR provider."""
    try:
        _, buffer = cv2.imencode('.jpg', roi_frame)
        image_base64 = base64.b64encode(buffer).decode('utf-8')

        config = provider_config or {}
        api_key = config.get('api_key', camera.ai_api_key)
        api_url = config.get('api_url', camera.ai_api_url)
        model = config.get('model', camera.ai_model)

        if provider_name == 'huggingface':
            result = AIService._call_huggingface(image_base64, 'ocr', api_key, api_url, model)
        elif provider_name == 'openrouter':
            result = AIService._call_openrouter(image_base64, 'ocr', api_key, model)
        else:
            result = AIService.enhance_ocr(image_base64, "extract numeric value only, respond with just the number", camera)

        if result and result != 'none':
            # Extract numeric value - always positive
            numbers = re.findall(r'[-+]?\d*\.?\d+', result)
            value = str(abs(float(numbers[0]))) if numbers else None
            return ProviderResult(provider=provider_name, value=value, raw_text=result, confidence=90.0)
        else:
            return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error='No value extracted')

    except Exception as e:
        logger.error(f"AI provider {provider_name} error: {e}")
        return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error=str(e))


def run_openai(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'openai')

def run_anthropic(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'anthropic')

def run_google(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'google')

def run_ollama(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'ollama')

def run_custom(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'custom')

def run_huggingface(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'huggingface')

def run_openrouter(roi_frame, camera, provider_config, preprocess_fn):
    return run(roi_frame, camera, provider_config, preprocess_fn, 'openrouter')
