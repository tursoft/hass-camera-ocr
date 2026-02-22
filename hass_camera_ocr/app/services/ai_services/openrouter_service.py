"""OpenRouter API service."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_openrouter(image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
    """Call OpenRouter API (OpenAI-compatible, aggregates many AI models)."""
    model = model or DEFAULT_MODELS['openrouter']

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}',
        'HTTP-Referer': 'https://github.com/tursoft/hass-camera-ocr',
        'X-Title': 'Camera OCR'
    }

    data = {
        'model': model,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': get_prompt(task)},
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_base64}'}}
            ]
        }],
        'max_tokens': 300
    }

    req = urllib.request.Request(
        'https://openrouter.ai/api/v1/chat/completions',
        data=json.dumps(data).encode('utf-8'),
        headers=headers,
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
        return result['choices'][0]['message']['content'].strip()
