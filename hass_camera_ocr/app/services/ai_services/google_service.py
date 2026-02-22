"""Google Gemini API service."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_google(image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
    """Call Google Gemini API."""
    model = model or DEFAULT_MODELS['google']

    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

    data = {
        'contents': [{
            'parts': [
                {'text': get_prompt(task)},
                {'inline_data': {'mime_type': 'image/jpeg', 'data': image_base64}}
            ]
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
        return result['candidates'][0]['content']['parts'][0]['text'].strip()
