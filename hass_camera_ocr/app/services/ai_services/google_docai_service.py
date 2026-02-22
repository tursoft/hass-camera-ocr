"""Google Document AI API service."""

import re
import json
import urllib.request

from config import logger


def call_google_docai(image_base64: str, api_key: str = None, api_url: str = None) -> str:
    """Call Google Document AI API for OCR."""
    # Document AI requires project ID and processor ID in the URL
    processor_path = api_url or ''
    if not processor_path:
        logger.error("Google Document AI requires processor path in API URL field")
        return 'none'

    url = f'https://documentai.googleapis.com/v1/{processor_path}:process'

    data = {
        'rawDocument': {
            'content': image_base64,
            'mimeType': 'image/jpeg'
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        },
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            document = result.get('document', {})
            full_text = document.get('text', '').strip()
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
            return 'none'
    except Exception as e:
        logger.error(f"Google Document AI error: {e}")
        return 'none'
