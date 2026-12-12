"""Shared utilities for AI vision OCR providers."""

import re
import base64

import cv2

from models import ProviderResult

# First number in the answer; a comma decimal ("1,5") is accepted as well as a dot.
_NUMBER = re.compile(r'\d+(?:[.,]\d+)?')


def encode_frame(roi_frame):
    """Encode OpenCV frame to base64 JPEG string."""
    _, buffer = cv2.imencode('.jpg', roi_frame)
    return base64.b64encode(buffer).decode('utf-8')


def make_result(provider_name, result):
    """Convert a model's text answer to a ProviderResult.

    The prompt asks for only the number or 'none'; models still add units or words
    ("58°C", "The display shows 58"), so the first number in the answer is used.
    """
    text = (result or '').strip()
    match = None
    if text and text.lower().strip(' .!') != 'none':
        match = _NUMBER.search(text)
    if not match:
        return ProviderResult(provider=provider_name, value=None, raw_text=text, confidence=0,
                              error='No value extracted')
    value = str(float(match.group().replace(',', '.')))
    return ProviderResult(provider=provider_name, value=value, raw_text=text, confidence=90.0)


def make_error(provider_name, error):
    """Create error ProviderResult."""
    return ProviderResult(provider=provider_name, value=None, raw_text='', confidence=0, error=str(error))
