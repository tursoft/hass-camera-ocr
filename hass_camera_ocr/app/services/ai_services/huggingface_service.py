"""Hugging Face Inference API service."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_huggingface(image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
    """Call Hugging Face Inference API (OpenAI-compatible chat completion with vision)."""
    model = model or DEFAULT_MODELS['huggingface']

    # Support custom Inference Endpoints or default HF Inference API
    if api_url:
        api_url = api_url.rstrip('/')
        if not api_url.endswith('/v1/chat/completions'):
            api_url = f'{api_url}/v1/chat/completions'
    else:
        api_url = f'https://api-inference.huggingface.co/models/{model}/v1/chat/completions'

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

    with urllib.request.urlopen(req, timeout=60) as response:
        result = json.loads(response.read().decode('utf-8'))
        return result['choices'][0]['message']['content'].strip()
