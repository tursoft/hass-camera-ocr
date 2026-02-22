"""Mistral OCR API service."""

import re
import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS


def call_mistral_ocr(image_base64: str, api_key: str = None) -> str:
    """Call Mistral OCR API (dedicated OCR endpoint)."""
    url = 'https://api.mistral.ai/v1/ocr'

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }

    data = {
        'model': DEFAULT_MODELS['mistral-ocr'],
        'document': {
            'type': 'image_url',
            'image_url': f'data:image/jpeg;base64,{image_base64}'
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode('utf-8'),
        headers=headers,
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
        pages = result.get('pages', [])
        full_text = ' '.join(p.get('markdown', '') for p in pages).strip()
        numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
        if numbers:
            return numbers[0]
        return 'none'
