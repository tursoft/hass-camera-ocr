"""OCR providers package. Provides a registry of all OCR provider run functions."""

from ocr_providers.tesseract_provider import run as tesseract_run
from ocr_providers.ml_provider import run as ml_run
from ocr_providers.easyocr_provider import run as easyocr_run
from ocr_providers.paddleocr_provider import run as paddleocr_run
from ocr_providers.opencv_segments import recognize_7segment_digits
from ocr_providers import cloud_providers
from ocr_providers import ai_providers

from models import ProviderResult
from config import logger

import re
import cv2


def _run_opencv_segments(roi_frame, camera, provider_config, preprocess_fn):
    """Run OpenCV 7-segment display recognition."""
    try:
        best_value, best_raw, best_conf = None, '', 0
        methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

        for method in methods:
            processed = preprocess_fn(roi_frame, method)
            # Try both normal and inverted
            for variant in [processed, cv2.bitwise_not(processed)]:
                try:
                    value, raw_text, confidence = recognize_7segment_digits(variant)
                    if value is not None and confidence > best_conf:
                        best_value, best_raw, best_conf = value, raw_text, confidence
                    if best_conf > 80:
                        break
                except:
                    continue
            if best_conf > 80:
                break

        if best_value is not None:
            return ProviderResult(
                provider='opencv-segments',
                value=best_value,
                raw_text=best_raw,
                confidence=best_conf
            )
        return ProviderResult(provider='opencv-segments', value=None, raw_text='',
                             confidence=0, error='No digits detected')

    except Exception as e:
        logger.error(f"OpenCV segments error: {e}")
        return ProviderResult(provider='opencv-segments', value=None, raw_text='',
                             confidence=0, error=str(e))


# Provider registry: maps provider name -> run(roi_frame, camera, provider_config, preprocess_fn) -> ProviderResult
PROVIDER_REGISTRY = {
    'tesseract': tesseract_run,
    'ml': ml_run,
    'easyocr': easyocr_run,
    'paddleocr': paddleocr_run,
    'opencv-segments': _run_opencv_segments,
    # Cloud OCR providers
    'google-vision': cloud_providers.run_google_vision,
    'azure-ocr': cloud_providers.run_azure_ocr,
    'aws-textract': cloud_providers.run_aws_textract,
    'mistral-ocr': cloud_providers.run_mistral_ocr,
    'gemini-flash': cloud_providers.run_gemini_flash,
    'ocr-space': cloud_providers.run_ocr_space,
    'mindee': cloud_providers.run_mindee,
    # AI vision providers
    'openai': ai_providers.run_openai,
    'anthropic': ai_providers.run_anthropic,
    'google': ai_providers.run_google,
    'ollama': ai_providers.run_ollama,
    'custom': ai_providers.run_custom,
    'huggingface': ai_providers.run_huggingface,
    'openrouter': ai_providers.run_openrouter,
}

__all__ = ['PROVIDER_REGISTRY', 'recognize_7segment_digits']
