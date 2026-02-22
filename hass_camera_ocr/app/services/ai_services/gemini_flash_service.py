"""Google Gemini Flash API service with rate limit retry."""

import json
import time
import urllib.request
import urllib.error

from config import logger
from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_gemini_flash(image_base64: str, api_key: str = None, model: str = None) -> str:
    """Call Google Gemini Flash API for OCR extraction with retry on rate limit."""
    model = model or DEFAULT_MODELS['gemini-flash']

    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

    data = {
        'contents': [{
            'parts': [
                {'text': get_prompt('ocr')},
                {'inline_data': {'mime_type': 'image/jpeg', 'data': image_base64}}
            ]
        }],
        'generationConfig': {
            'maxOutputTokens': 100,
            'temperature': 0.0
        }
    }

    max_retries = 3
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result['candidates'][0]['content']['parts'][0]['text'].strip()
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                wait = (attempt + 1) * 2  # 2s, 4s
                logger.warning(f"Gemini Flash rate limited (429), retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            raise
