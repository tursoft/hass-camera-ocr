"""Data models for Camera OCR."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CameraConfig:
    """Camera configuration."""
    name: str
    stream_url: str
    username: str = ""
    password: str = ""
    value_name: str = "Value"
    unit: str = ""
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    roi_rotation: int = 0  # ROI rotation in degrees (0, 90, 180, 270 or any angle)
    preprocessing: str = "auto"
    template_name: str = ""
    use_template_matching: bool = False
    min_value: Optional[float] = None  # Expected minimum value (for filtering bad OCR)
    max_value: Optional[float] = None  # Expected maximum value (for filtering bad OCR)
    # AI configuration per camera (legacy single provider)
    ai_provider: str = "none"  # none, openai, anthropic, google, ollama, custom, google-vision, azure-ocr, aws-textract, ml
    ai_api_key: str = ""
    ai_api_url: str = ""  # For Ollama, custom endpoints
    ai_model: str = ""
    ai_region: str = ""  # AWS region for Textract
    ai_enabled_for_ocr: bool = False
    ai_enabled_for_description: bool = False
    # Multi-provider support - enabled providers and their configs
    ocr_providers: list = field(default_factory=list)  # List of enabled providers: ['tesseract', 'ml', 'google-vision', etc.]
    provider_configs: dict = field(default_factory=dict)  # Provider-specific configs: {'google-vision': {'api_key': '...'}, ...}
    use_ml_roi_locator: bool = False  # Use ML to auto-locate ROI in frames
    views: list = field(default_factory=list)  # List of view dicts for patrol camera support


@dataclass
class ProviderResult:
    """Result from a single OCR provider."""
    provider: str
    value: Optional[str]
    raw_text: str
    confidence: float
    error: Optional[str] = None


@dataclass
class ExtractedValue:
    """Extracted value from camera."""
    camera_name: str
    value: Optional[float]
    raw_text: str
    confidence: float
    timestamp: float
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    roi_rotation: int = 0  # ROI rotation in degrees
    error: Optional[str] = None
    video_description: str = ""  # AI-generated scene description
    provider_results: list = field(default_factory=list)  # List of ProviderResult from all providers
    selected_provider: str = "tesseract"  # Provider that provided the best result


@dataclass
class DiscoveredCamera:
    """Discovered camera from network scan."""
    ip: str
    port: int
    manufacturer: str = ""
    model: str = ""
    name: str = ""
    stream_url: str = ""


@dataclass
class AIProviderConfig:
    """AI provider configuration."""
    provider: str = "none"  # none, openai, anthropic, google, ollama, custom, google-vision, azure-ocr, aws-textract
    api_key: str = ""
    api_url: str = ""  # For Ollama, custom endpoints, or cloud OCR endpoints
    model: str = ""  # Model name
    region: str = ""  # AWS region for Textract
    enabled_for_ocr: bool = False
    enabled_for_description: bool = False
