"""AI service for OCR enhancement and scene description."""

import os
import re
import json
import time
import base64
from dataclasses import asdict
from typing import Optional

from config import logger, CONFIG_PATH
from models import AIProviderConfig, CameraConfig


class AIService:
    """AI service for OCR enhancement and scene description."""

    # Storage path for AI config
    AI_CONFIG_PATH = os.path.join(CONFIG_PATH, 'ai_config.json')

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

    _config: Optional[AIProviderConfig] = None

    @classmethod
    def load_config(cls) -> AIProviderConfig:
        """Load AI configuration."""
        if cls._config is not None:
            return cls._config

        try:
            if os.path.exists(cls.AI_CONFIG_PATH):
                with open(cls.AI_CONFIG_PATH, 'r') as f:
                    data = json.load(f)
                    cls._config = AIProviderConfig(**data)
            else:
                cls._config = AIProviderConfig()
        except Exception as e:
            logger.error(f"Error loading AI config: {e}")
            cls._config = AIProviderConfig()

        return cls._config

    @classmethod
    def save_config(cls, config: AIProviderConfig):
        """Save AI configuration."""
        cls._config = config
        try:
            with open(cls.AI_CONFIG_PATH, 'w') as f:
                json.dump(asdict(config), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving AI config: {e}")

    @classmethod
    def get_config(cls) -> dict:
        """Get AI configuration as dict (hide API key)."""
        config = cls.load_config()
        return {
            'provider': config.provider,
            'api_url': config.api_url,
            'model': config.model,
            'region': config.region,
            'enabled_for_ocr': config.enabled_for_ocr,
            'enabled_for_description': config.enabled_for_description,
            'has_api_key': bool(config.api_key)
        }

    @classmethod
    def describe_scene(cls, image_base64: str, camera: CameraConfig = None) -> str:
        """Generate scene description using AI."""
        # Use camera-specific config if provided, otherwise fall back to global
        if camera and camera.ai_provider != 'none':
            provider = camera.ai_provider
            enabled = camera.ai_enabled_for_description
            api_key = camera.ai_api_key
            api_url = camera.ai_api_url
            model = camera.ai_model
            region = camera.ai_region
        else:
            config = cls.load_config()
            provider = config.provider
            enabled = config.enabled_for_description
            api_key = config.api_key
            api_url = config.api_url
            model = config.model
            region = config.region

        if not enabled or provider == 'none':
            return ""

        try:
            if provider == 'openai' or provider == 'custom':
                return cls._call_openai(image_base64, "scene", api_key, api_url, model)
            elif provider == 'anthropic':
                return cls._call_anthropic(image_base64, "scene", api_key, model)
            elif provider == 'google':
                return cls._call_google(image_base64, "scene", api_key, model)
            elif provider == 'ollama':
                return cls._call_ollama(image_base64, "scene", api_url, model)
        except Exception as e:
            logger.error(f"AI scene description error: {e}")
            return f"Error: {str(e)}"

        return ""

    @classmethod
    def enhance_ocr(cls, image_base64: str, roi_image_base64: str = None, camera: CameraConfig = None) -> Optional[str]:
        """Use AI to extract/verify OCR value."""
        # Use camera-specific config if provided, otherwise fall back to global
        if camera and camera.ai_provider != 'none':
            provider = camera.ai_provider
            enabled = camera.ai_enabled_for_ocr
            api_key = camera.ai_api_key
            api_url = camera.ai_api_url
            model = camera.ai_model
            region = camera.ai_region
        else:
            config = cls.load_config()
            provider = config.provider
            enabled = config.enabled_for_ocr
            api_key = config.api_key
            api_url = config.api_url
            model = config.model
            region = config.region

        if not enabled or provider == 'none':
            return None

        image_to_use = roi_image_base64 or image_base64

        try:
            if provider == 'openai' or provider == 'custom':
                return cls._call_openai(image_to_use, "ocr", api_key, api_url, model)
            elif provider == 'anthropic':
                return cls._call_anthropic(image_to_use, "ocr", api_key, model)
            elif provider == 'google':
                return cls._call_google(image_to_use, "ocr", api_key, model)
            elif provider == 'ollama':
                return cls._call_ollama(image_to_use, "ocr", api_url, model)
            elif provider == 'google-vision':
                return cls._call_google_vision(image_to_use, api_key)
            elif provider == 'google-docai':
                return cls._call_google_docai(image_to_use, api_key, api_url)
            elif provider == 'azure-ocr':
                return cls._call_azure_ocr(image_to_use, api_key, api_url)
            elif provider == 'aws-textract':
                return cls._call_aws_textract(image_to_use, api_key, region)
        except Exception as e:
            logger.error(f"AI OCR error: {e}")

        return None

    @classmethod
    def _get_prompt(cls, task: str) -> str:
        """Get prompt for task."""
        if task == "scene":
            return "Describe this camera scene in one concise sentence. Include: location type, weather/lighting, time of day if visible, any people or activities, and notable objects. Be factual and brief."
        elif task == "ocr":
            return "Extract the numeric value shown in this image. Return ONLY the number (with decimal point if present). If no number is visible, return 'none'."
        return ""

    @classmethod
    def _call_openai(cls, image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
        """Call OpenAI API or OpenAI-compatible custom endpoint."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['openai']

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
                    {'type': 'text', 'text': cls._get_prompt(task)},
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

    @classmethod
    def _call_anthropic(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call Anthropic API."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['anthropic']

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
                    {'type': 'text', 'text': cls._get_prompt(task)}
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

    @classmethod
    def _call_google(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call Google Gemini API."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['google']

        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

        data = {
            'contents': [{
                'parts': [
                    {'text': cls._get_prompt(task)},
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

    @classmethod
    def _call_gemini_flash(cls, image_base64: str, api_key: str = None, model: str = None) -> str:
        """Call Google Gemini Flash API for OCR extraction with retry on rate limit."""
        import urllib.request
        import urllib.error

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['gemini-flash']

        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

        data = {
            'contents': [{
                'parts': [
                    {'text': cls._get_prompt('ocr')},
                    {'inline_data': {'mime_type': 'image/jpeg', 'data': image_base64}}
                ]
            }],
            'generationConfig': {
                'maxOutputTokens': 100,
                'temperature': 0.0
            }
        }

        max_retries = 3
        for attempt in range(max_retries):
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST'
            )

            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    result = json.loads(response.read().decode('utf-8'))
                    return result['candidates'][0]['content']['parts'][0]['text'].strip()
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    wait = (attempt + 1) * 2  # 2s, 4s
                    logger.warning(f"Gemini Flash rate limited (429), retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise

    @classmethod
    def _call_ollama(cls, image_base64: str, task: str, api_url: str = None, model: str = None) -> str:
        """Call Ollama API (local)."""
        import urllib.request

        if not api_url:
            config = cls.load_config()
            api_url = config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['ollama']
        api_url = api_url or 'http://localhost:11434'

        data = {
            'model': model,
            'prompt': cls._get_prompt(task),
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

    @classmethod
    def _call_google_vision(cls, image_base64: str, api_key: str = None) -> str:
        """Call Google Cloud Vision API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key

        url = f'https://vision.googleapis.com/v1/images:annotate?key={api_key}'

        data = {
            'requests': [{
                'image': {'content': image_base64},
                'features': [{'type': 'TEXT_DETECTION', 'maxResults': 10}]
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
            annotations = result.get('responses', [{}])[0].get('textAnnotations', [])
            if annotations:
                # First annotation contains the full text
                full_text = annotations[0].get('description', '').strip()
                # Extract numeric value from the text
                numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                if numbers:
                    return numbers[0]
            return 'none'

    # Alias for provider dispatch compatibility
    _call_google_vision_ocr = _call_google_vision

    @classmethod
    def _call_google_docai(cls, image_base64: str, api_key: str = None, api_url: str = None) -> str:
        """Call Google Document AI API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url

        # Document AI requires project ID and processor ID in the URL
        processor_path = api_url or ''
        if not processor_path:
            logger.error("Google Document AI requires processor path in API URL field")
            return 'none'

        url = f'https://documentai.googleapis.com/v1/{processor_path}:process'

        data = {
            'rawDocument': {
                'content': image_base64,
                'mimeType': 'image/jpeg'
            }
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {api_key}'
            },
            method='POST'
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode('utf-8'))
                # Extract text from Document AI response
                document = result.get('document', {})
                full_text = document.get('text', '').strip()
                # Extract numeric value from the text
                numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                if numbers:
                    return numbers[0]
                return 'none'
        except Exception as e:
            logger.error(f"Google Document AI error: {e}")
            return 'none'

    @classmethod
    def _call_azure_ocr(cls, image_base64: str, api_key: str = None, api_url: str = None) -> str:
        """Call Azure Computer Vision API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url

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
                    # Extract numeric value
                    numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                    if numbers:
                        return numbers[0]
                    return 'none'
                elif status == 'failed':
                    return 'none'

        return 'none'

    @classmethod
    def _call_aws_textract(cls, image_base64: str, api_key: str = None, region: str = None) -> str:
        """Call AWS Textract API for OCR."""
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            region = region or config.region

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
            # Extract numeric value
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

    @classmethod
    def _call_mistral_ocr(cls, image_base64: str, api_key: str = None) -> str:
        """Call Mistral OCR API (dedicated OCR endpoint)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key

        url = 'https://api.mistral.ai/v1/ocr'

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        }

        data = {
            'model': cls.DEFAULT_MODELS['mistral-ocr'],
            'document': {
                'type': 'image_url',
                'image_url': f'data:image/jpeg;base64,{image_base64}'
            }
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            # Extract text from pages[].markdown
            pages = result.get('pages', [])
            full_text = ' '.join(p.get('markdown', '') for p in pages).strip()
            # Extract numeric value from the text
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
            return 'none'

    @classmethod
    def _call_ocr_space(cls, image_base64: str, api_key: str = None, engine: str = '2') -> str:
        """Call OCR.space API for OCR."""
        import urllib.request
        import urllib.parse

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key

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

    @classmethod
    def _call_mindee(cls, image_base64: str, api_key: str = None, model: str = None) -> str:
        """Call Mindee OCR API (V1 synchronous predict endpoint)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['mindee']

        url = f'https://api.mindee.net/v1/products/mindee/{model}/predict'

        # Decode base64 image to raw bytes for multipart upload
        image_bytes = base64.b64decode(image_base64)

        # Build multipart/form-data manually
        boundary = '----MindeeOCRBoundary'
        body = (
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="document"; filename="image.jpg"\r\n'
            f'Content-Type: image/jpeg\r\n\r\n'
        ).encode('utf-8') + image_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                'Authorization': f'Token {api_key}',
                'Content-Type': f'multipart/form-data; boundary={boundary}'
            },
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))

            # Try to extract text from OCR results
            all_text = []

            # Method 1: Full text from OCR engine (mvision)
            ocr_data = result.get('document', {}).get('ocr', {})
            for engine_key, engine_data in ocr_data.items():
                for page in engine_data.get('pages', []):
                    for word in page.get('all_words', []):
                        all_text.append(word.get('text', ''))

            # Method 2: Try prediction fields for numeric values
            if not all_text:
                pages = result.get('document', {}).get('inference', {}).get('pages', [])
                for page in pages:
                    prediction = page.get('prediction', {})
                    for field_name, field_val in prediction.items():
                        if isinstance(field_val, dict) and field_val.get('value') is not None:
                            all_text.append(str(field_val['value']))
                        elif isinstance(field_val, list):
                            for item in field_val:
                                if isinstance(item, dict) and item.get('value') is not None:
                                    all_text.append(str(item['value']))

            full_text = ' '.join(all_text).strip()
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
            return 'none'

    @classmethod
    def _call_huggingface(cls, image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
        """Call Hugging Face Inference API (OpenAI-compatible chat completion with vision)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['huggingface']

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
                    {'type': 'text', 'text': cls._get_prompt(task)},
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

    @classmethod
    def _call_openrouter(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call OpenRouter API (OpenAI-compatible, aggregates many AI models)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['openrouter']

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
            'HTTP-Referer': 'https://github.com/tursoft/hass-camera-ocr',
            'X-Title': 'Camera OCR'
        }

        data = {
            'model': model,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': cls._get_prompt(task)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_base64}'}}
                ]
            }],
            'max_tokens': 300
        }

        req = urllib.request.Request(
            'https://openrouter.ai/api/v1/chat/completions',
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['choices'][0]['message']['content'].strip()
