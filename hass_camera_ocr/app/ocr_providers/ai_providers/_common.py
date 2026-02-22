"""Shared utilities for AI vision OCR providers."""

import re
import base64

import cv2

from models import ProviderResult


def encode_frame(roi_frame):
    """Encode OpenCV frame to base64 JPEG string."""
    _, buffer = cv2.imencode('.jpg', roi_frame)
    return base64.b64encode(buffer).decode('utf-8')


def make_result(provider_name, result):
    """Convert raw OCR text result to ProviderResult."""
    if result and result != 'none':
        numbers = re.findall(r'[-+]?\d*\.?\d+', result)
        value = str(abs(float(numbers[0]))) if numbers else None
        return ProviderResult(provider=provider_name, value=value, raw_text=result, confidence=90.0)
    return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error='No value extracted')


def make_error(provider_name, error):
    """Create error ProviderResult."""
    return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error=str(error))
