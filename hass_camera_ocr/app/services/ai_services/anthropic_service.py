"""Anthropic API service."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_anthropic(image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
    """Call Anthropic API."""
    model = model or DEFAULT_MODELS['anthropic']

    headers = {
        'Content-Type': 'application/json',
        'x-api-key': api_key,
        'anthropic-version': '2023-06-01'
    }

    data = {
        'model': model,
        'max_tokens': 300,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': image_base64}},
                {'type': 'text', 'text': get_prompt(task)}
            ]
        }]
    }

    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=json.dumps(data).encode('utf-8'),
        headers=headers,
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
        return result['content'][0]['text'].strip()
