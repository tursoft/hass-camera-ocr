"""EasyOCR provider."""

import re

import cv2

from config import logger, EASYOCR_AVAILABLE
import config as cfg
from models import ProviderResult


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run EasyOCR with multiple preprocessing methods."""
    if not EASYOCR_AVAILABLE:
        return ProviderResult(provider='easyocr', value=None, raw_text='',
                             confidence=0, error='EasyOCR not available. Install easyocr package.')

    try:
        import easyocr

        # Initialize reader on first use (lazy loading)
        if cfg.easyocr_reader is None:
            logger.info("Initializing EasyOCR reader...")
            cfg.easyocr_reader = easyocr.Reader(['en'], gpu=False)
            logger.info("EasyOCR reader initialized")

        best_value, best_raw, best_conf = None, '', 0
        methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

        for method in methods:
            processed = preprocess_fn(roi_frame, method)
            # Try both normal and inverted
            for variant in [processed, cv2.bitwise_not(processed)]:
                try:
                    results = cfg.easyocr_reader.readtext(
                        variant,
                        allowlist='0123456789.-',
                        text_threshold=0.3,
                        low_text=0.3
                    )
                    if results:
                        raw_texts = [r[1] for r in results]
                        confidences = [r[2] for r in results]
                        raw_text = ' '.join(raw_texts)
                        avg_confidence = sum(confidences) / len(confidences) * 100

                        numbers = re.findall(r'[-+]?\d*\.?\d+', raw_text)
                        value = str(abs(float(numbers[0]))) if numbers else None

                        if value is not None and avg_confidence > best_conf:
                            best_value, best_raw, best_conf = value, raw_text, avg_confidence
                        if best_conf > 90:
                            break
                except:
                    continue
            if best_conf > 90:
                break

        if best_value is not None:
            return ProviderResult(
                provider='easyocr',
                value=best_value,
                raw_text=best_raw,
                confidence=best_conf
            )
        return ProviderResult(provider='easyocr', value=None, raw_text='',
                             confidence=0, error='No text detected')

    except Exception as e:
        logger.error(f"EasyOCR error: {e}")
        return ProviderResult(provider='easyocr', value=None, raw_text='',
                             confidence=0, error=str(e))
