"""AI services package. Provides AIService class for OCR enhancement and scene description."""

import os
import json
from dataclasses import asdict
from typing import Optional

from config import logger, CONFIG_PATH
from models import AIProviderConfig, CameraConfig
from services.ai_services.constants import DEFAULT_MODELS, get_prompt

# Import all standalone service functions
from services.ai_services.openai_service import call_openai
from services.ai_services.anthropic_service import call_anthropic
from services.ai_services.google_service import call_google
from services.ai_services.gemini_flash_service import call_gemini_flash
from services.ai_services.ollama_service import call_ollama
from services.ai_services.google_vision_service import call_google_vision
from services.ai_services.google_docai_service import call_google_docai
from services.ai_services.azure_ocr_service import call_azure_ocr
from services.ai_services.aws_textract_service import call_aws_textract
from services.ai_services.mistral_ocr_service import call_mistral_ocr
from services.ai_services.ocr_space_service import call_ocr_space
from services.ai_services.mindee_service import call_mindee
from services.ai_services.huggingface_service import call_huggingface
from services.ai_services.openrouter_service import call_openrouter


class AIService:
    """AI service for OCR enhancement and scene description."""

    # Storage path for AI config
    AI_CONFIG_PATH = os.path.join(CONFIG_PATH, 'ai_config.json')

    # Default models for each provider
    DEFAULT_MODELS = DEFAULT_MODELS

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
    def _get_prompt(cls, task: str) -> str:
        """Get prompt for task."""
        return get_prompt(task)

    @classmethod
    def describe_scene(cls, image_base64: str, camera: CameraConfig = None) -> str:
        """Generate scene description using AI."""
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
                return call_openai(image_base64, "scene", api_key, api_url, model)
            elif provider == 'anthropic':
                return call_anthropic(image_base64, "scene", api_key, model)
            elif provider == 'google':
                return call_google(image_base64, "scene", api_key, model)
            elif provider == 'ollama':
                return call_ollama(image_base64, "scene", api_url, model)
        except Exception as e:
            logger.error(f"AI scene description error: {e}")
            return f"Error: {str(e)}"

        return ""

    @classmethod
    def enhance_ocr(cls, image_base64: str, roi_image_base64: str = None, camera: CameraConfig = None) -> Optional[str]:
        """Use AI to extract/verify OCR value."""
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
                return call_openai(image_to_use, "ocr", api_key, api_url, model)
            elif provider == 'anthropic':
                return call_anthropic(image_to_use, "ocr", api_key, model)
            elif provider == 'google':
                return call_google(image_to_use, "ocr", api_key, model)
            elif provider == 'ollama':
                return call_ollama(image_to_use, "ocr", api_url, model)
            elif provider == 'google-vision':
                return call_google_vision(image_to_use, api_key)
            elif provider == 'google-docai':
                return call_google_docai(image_to_use, api_key, api_url)
            elif provider == 'azure-ocr':
                return call_azure_ocr(image_to_use, api_key, api_url)
            elif provider == 'aws-textract':
                return call_aws_textract(image_to_use, api_key, region)
        except Exception as e:
            logger.error(f"AI OCR error: {e}")

        return None

    # Backward-compatible classmethods that delegate to standalone functions
    @classmethod
    def _call_openai(cls, image_base64, task, api_key=None, api_url=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model
        return call_openai(image_base64, task, api_key, api_url, model)

    @classmethod
    def _call_anthropic(cls, image_base64, task, api_key=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model
        return call_anthropic(image_base64, task, api_key, model)

    @classmethod
    def _call_google(cls, image_base64, task, api_key=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model
        return call_google(image_base64, task, api_key, model)

    @classmethod
    def _call_gemini_flash(cls, image_base64, api_key=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model
        return call_gemini_flash(image_base64, api_key, model)

    @classmethod
    def _call_ollama(cls, image_base64, task, api_url=None, model=None):
        if not api_url:
            config = cls.load_config()
            api_url = config.api_url
            model = model or config.model
        return call_ollama(image_base64, task, api_url, model)

    @classmethod
    def _call_google_vision(cls, image_base64, api_key=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
        return call_google_vision(image_base64, api_key)

    _call_google_vision_ocr = _call_google_vision

    @classmethod
    def _call_google_docai(cls, image_base64, api_key=None, api_url=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
        return call_google_docai(image_base64, api_key, api_url)

    @classmethod
    def _call_azure_ocr(cls, image_base64, api_key=None, api_url=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
        return call_azure_ocr(image_base64, api_key, api_url)

    @classmethod
    def _call_aws_textract(cls, image_base64, api_key=None, region=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            region = region or config.region
        return call_aws_textract(image_base64, api_key, region)

    @classmethod
    def _call_mistral_ocr(cls, image_base64, api_key=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
        return call_mistral_ocr(image_base64, api_key)

    @classmethod
    def _call_ocr_space(cls, image_base64, api_key=None, engine='2'):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
        return call_ocr_space(image_base64, api_key, engine)

    @classmethod
    def _call_mindee(cls, image_base64, api_key=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model
        return call_mindee(image_base64, api_key, model)

    @classmethod
    def _call_huggingface(cls, image_base64, task, api_key=None, api_url=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model
        return call_huggingface(image_base64, task, api_key, api_url, model)

    @classmethod
    def _call_openrouter(cls, image_base64, task, api_key=None, model=None):
        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model
        return call_openrouter(image_base64, task, api_key, model)


__all__ = [
    'AIService',
    'call_openai', 'call_anthropic', 'call_google', 'call_gemini_flash',
    'call_ollama', 'call_google_vision', 'call_google_docai', 'call_azure_ocr',
    'call_aws_textract', 'call_mistral_ocr', 'call_ocr_space', 'call_mindee',
    'call_huggingface', 'call_openrouter',
    'DEFAULT_MODELS', 'get_prompt'
]
