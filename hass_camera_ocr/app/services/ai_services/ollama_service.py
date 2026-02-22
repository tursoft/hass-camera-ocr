"""Ollama local API service."""

import json
import urllib.request

from services.ai_services.constants import DEFAULT_MODELS, get_prompt


def call_ollama(image_base64: str, task: str, api_url: str = None, model: str = None) -> str:
    """Call Ollama API (local)."""
    model = model or DEFAULT_MODELS['ollama']
    api_url = api_url or 'http://localhost:11434'

    data = {
        'model': model,
        'prompt': get_prompt(task),
        'images': [image_base64],
        'stream': False
    }

    req = urllib.request.Request(
        f'{api_url}/api/generate',
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=60) as response:
        result = json.loads(response.read().decode('utf-8'))
        return result.get('response', '').strip()
