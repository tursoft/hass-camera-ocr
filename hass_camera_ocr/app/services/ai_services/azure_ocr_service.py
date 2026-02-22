"""Azure Computer Vision API service."""

import re
import json
import time
import base64
import urllib.request


def call_azure_ocr(image_base64: str, api_key: str = None, api_url: str = None) -> str:
    """Call Azure Computer Vision API for OCR."""
    endpoint = api_url or 'https://westus.api.cognitive.microsoft.com'
    endpoint = endpoint.rstrip('/')

    # First, submit the read request
    url = f'{endpoint}/vision/v3.2/read/analyze'

    image_data = base64.b64decode(image_base64)

    req = urllib.request.Request(
        url,
        data=image_data,
        headers={
            'Content-Type': 'application/octet-stream',
            'Ocp-Apim-Subscription-Key': api_key
        },
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        operation_location = response.headers.get('Operation-Location')

    if not operation_location:
        return 'none'

    # Poll for results
    for _ in range(10):
        time.sleep(1)
        req = urllib.request.Request(
            operation_location,
            headers={'Ocp-Apim-Subscription-Key': api_key},
            method='GET'
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            status = result.get('status')
            if status == 'succeeded':
                text_lines = []
                for read_result in result.get('analyzeResult', {}).get('readResults', []):
                    for line in read_result.get('lines', []):
                        text_lines.append(line.get('text', ''))
                full_text = ' '.join(text_lines)
                numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                if numbers:
                    return numbers[0]
                return 'none'
            elif status == 'failed':
                return 'none'

    return 'none'
