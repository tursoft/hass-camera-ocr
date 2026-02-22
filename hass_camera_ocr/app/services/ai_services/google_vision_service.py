"""Google Cloud Vision API service."""

import re
import json
import urllib.request


def call_google_vision(image_base64: str, api_key: str = None) -> str:
    """Call Google Cloud Vision API for OCR."""
    url = f'https://vision.googleapis.com/v1/images:annotate?key={api_key}'

    data = {
        'requests': [{
            'image': {'content': image_base64},
            'features': [{'type': 'TEXT_DETECTION', 'maxResults': 10}]
        }]
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
        annotations = result.get('responses', [{}])[0].get('textAnnotations', [])
        if annotations:
            full_text = annotations[0].get('description', '').strip()
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
        return 'none'
