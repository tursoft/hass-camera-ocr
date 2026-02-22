"""OCR.space API service."""

import re
import json
import urllib.request
import urllib.parse

from config import logger


def call_ocr_space(image_base64: str, api_key: str = None, engine: str = '2') -> str:
    """Call OCR.space API for OCR."""
    url = 'https://api.ocr.space/parse/image'

    # OCR.space uses form-encoded data (not JSON)
    form_data = urllib.parse.urlencode({
        'base64Image': f'data:image/jpeg;base64,{image_base64}',
        'language': 'eng',
        'OCREngine': engine,
        'scale': 'true',
        'isTable': 'true'
    }).encode('utf-8')

    req = urllib.request.Request(
        url,
        data=form_data,
        headers={
            'apikey': api_key
        },
        method='POST'
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))

        if result.get('IsErroredOnProcessing'):
            error_msg = result.get('ErrorMessage') or 'OCR.space processing error'
            logger.error(f"OCR.space error: {error_msg}")
            return 'none'

        parsed_results = result.get('ParsedResults', [])
        if parsed_results:
            full_text = parsed_results[0].get('ParsedText', '').strip()
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
        return 'none'
