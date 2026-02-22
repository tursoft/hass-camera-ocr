"""Constants and utilities shared across AI service modules."""

# Default models for each provider
DEFAULT_MODELS = {
    'openai': 'gpt-4o',
    'anthropic': 'claude-sonnet-4-20250514',
    'google': 'gemini-1.5-flash',
    'ollama': 'llava',
    'google-vision': 'document-text-detection',
    'google-docai': 'ocr-processor',
    'azure-ocr': 'read',
    'aws-textract': 'detect-document-text',
    'mistral-ocr': 'mistral-ocr-latest',
    'huggingface': 'zai-org/GLM-4.5V',
    'openrouter': 'google/gemini-2.0-flash-001',
    'gemini-flash': 'gemini-2.0-flash',
    'ocr-space': 'engine2',
    'mindee': 'invoices/v4'
}


def get_prompt(task: str) -> str:
    """Get prompt for task."""
    if task == "scene":
        return "Describe this camera scene in one concise sentence. Include: location type, weather/lighting, time of day if visible, any people or activities, and notable objects. Be factual and brief."
    elif task == "ocr":
        return "Extract the numeric value shown in this image. Return ONLY the number (with decimal point if present). If no number is visible, return 'none'."
    return ""
