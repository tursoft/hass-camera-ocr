"""Cloud OCR providers package: google-vision, azure-ocr, aws-textract, mistral-ocr, gemini-flash, ocr-space, mindee."""

from ocr_providers.cloud_providers.google_vision import run as run_google_vision
from ocr_providers.cloud_providers.azure_ocr import run as run_azure_ocr
from ocr_providers.cloud_providers.aws_textract import run as run_aws_textract
from ocr_providers.cloud_providers.mistral_ocr import run as run_mistral_ocr
from ocr_providers.cloud_providers.gemini_flash import run as run_gemini_flash
from ocr_providers.cloud_providers.ocr_space import run as run_ocr_space
from ocr_providers.cloud_providers.mindee import run as run_mindee

__all__ = [
    'run_google_vision', 'run_azure_ocr', 'run_aws_textract',
    'run_mistral_ocr', 'run_gemini_flash', 'run_ocr_space', 'run_mindee'
]
