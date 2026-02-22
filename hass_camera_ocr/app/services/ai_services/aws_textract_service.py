"""AWS Textract API service."""

import re
import base64

from config import logger


def call_aws_textract(image_base64: str, api_key: str = None, region: str = None) -> str:
    """Call AWS Textract API for OCR."""
    region = region or 'us-east-1'

    try:
        import boto3
        client = boto3.client(
            'textract',
            region_name=region,
            aws_access_key_id=api_key.split(':')[0] if ':' in api_key else api_key,
            aws_secret_access_key=api_key.split(':')[1] if ':' in api_key else ''
        )

        image_data = base64.b64decode(image_base64)
        response = client.detect_document_text(Document={'Bytes': image_data})

        text_lines = []
        for block in response.get('Blocks', []):
            if block['BlockType'] == 'LINE':
                text_lines.append(block.get('Text', ''))

        full_text = ' '.join(text_lines)
        numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
        if numbers:
            return numbers[0]
        return 'none'
    except ImportError:
        logger.error("boto3 not installed. Install with: pip install boto3")
        return 'none'
    except Exception as e:
        logger.error(f"AWS Textract error: {e}")
        return 'none'
