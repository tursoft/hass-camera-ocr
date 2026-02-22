"""OpenAI API service (also handles custom OpenAI-compatible endpoints)."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_openai(image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
    """Call OpenAI API or OpenAI-compatible custom endpoint."""
    model = model or DEFAULT_MODELS['openai']

    # Use custom URL if provided, otherwise use OpenAI default
    if api_url:
        api_url = api_url.rstrip('/')
        if not api_url.endswith('/chat/completions'):
            api_url = f'{api_url}/chat/completions'
    else:
        api_url = 'https://api.openai.com/v1/chat/completions'

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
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
        api_url,
        data=json.dumps(data).encode('utf-8'),
        headers=headers,
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
        return result['choices'][0]['message']['content'].strip()
