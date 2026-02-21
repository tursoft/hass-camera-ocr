"""PaddleOCR provider."""

import re

import cv2

from config import logger, PADDLEOCR_AVAILABLE
import config as cfg
from models import ProviderResult


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run PaddleOCR with multiple preprocessing methods."""
    if not PADDLEOCR_AVAILABLE:
        return ProviderResult(provider='paddleocr', value=None, raw_text='',
                             confidence=0, error='PaddleOCR not available. Install paddleocr package.')

    try:
        from paddleocr import PaddleOCR

        # Initialize PaddleOCR on first use (lazy loading)
        if cfg.paddleocr_engine is None:
            logger.info("Initializing PaddleOCR engine...")
            cfg.paddleocr_engine = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False, show_log=False)
            logger.info("PaddleOCR engine initialized")

        best_value, best_raw, best_conf = None, '', 0
        methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

        for method in methods:
            processed = preprocess_fn(roi_frame, method)
            # Try both normal and inverted
            for variant in [processed, cv2.bitwise_not(processed)]:
                try:
                    results = cfg.paddleocr_engine.ocr(variant, cls=True)
                    if results and results[0]:
                        raw_texts = []
                        confidences = []
                        for line in results[0]:
                            if line and len(line) >= 2:
                                text_info = line[1]
                                if isinstance(text_info, tuple) and len(text_info) >= 2:
                                    text = text_info[0]
                                    numeric_text = re.sub(r'[^0-9.\-]', '', text)
                                    if numeric_text:
                                        raw_texts.append(numeric_text)
                                        confidences.append(text_info[1])

                        if raw_texts:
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
                provider='paddleocr',
                value=best_value,
                raw_text=best_raw,
                confidence=best_conf
            )
        return ProviderResult(provider='paddleocr', value=None, raw_text='',
                             confidence=0, error='No text detected')

    except Exception as e:
        logger.error(f"PaddleOCR error: {e}")
        return ProviderResult(provider='paddleocr', value=None, raw_text='',
                             confidence=0, error=str(e))
