"""ML/TrOCR provider."""

from config import ML_AVAILABLE
from models import ProviderResult


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run ML-based OCR using TrOCR."""
    if not ML_AVAILABLE:
        return ProviderResult(provider='ml', value=None, raw_text='',
                             confidence=0, error='ML dependencies not available')

    try:
        from services.ml_service import MLService
        value, confidence = MLService.extract_text_trocr(roi_frame)
        return ProviderResult(
            provider='ml',
            value=value,
            raw_text=value,
            confidence=confidence
        )
    except Exception as e:
        return ProviderResult(provider='ml', value=None, raw_text='',
                             confidence=0, error=str(e))
