"""Mindee OCR API service."""

import re
import json
import base64
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS


def call_mindee(image_base64: str, api_key: str = None, model: str = None) -> str:
    """Call Mindee OCR API (V1 synchronous predict endpoint)."""
    model = model or DEFAULT_MODELS['mindee']

    url = f'https://api.mindee.net/v1/products/mindee/{model}/predict'

    # Decode base64 image to raw bytes for multipart upload
    image_bytes = base64.b64decode(image_base64)

    # Build multipart/form-data manually
    boundary = '----MindeeOCRBoundary'
    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="document"; filename="image.jpg"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'
    ).encode('utf-8') + image_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            'Authorization': f'Token {api_key}',
            'Content-Type': f'multipart/form-data; boundary={boundary}'
        },
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))

        # Try to extract text from OCR results
        all_text = []

        # Method 1: Full text from OCR engine (mvision)
        ocr_data = result.get('document', {}).get('ocr', {})
        for _, engine_data in ocr_data.items():
            for page in engine_data.get('pages', []):
                for word in page.get('all_words', []):
                    all_text.append(word.get('text', ''))

        # Method 2: Try prediction fields for numeric values
        if not all_text:
            pages = result.get('document', {}).get('inference', {}).get('pages', [])
            for page in pages:
                prediction = page.get('prediction', {})
                for _, field_val in prediction.items():
                    if isinstance(field_val, dict) and field_val.get('value') is not None:
                        all_text.append(str(field_val['value']))
                    elif isinstance(field_val, list):
                        for item in field_val:
                            if isinstance(item, dict) and item.get('value') is not None:
                                all_text.append(str(item['value']))

        full_text = ' '.join(all_text).strip()
        numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
        if numbers:
            return numbers[0]
        return 'none'
