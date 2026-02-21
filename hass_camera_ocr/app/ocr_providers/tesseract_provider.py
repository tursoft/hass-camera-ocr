"""Tesseract OCR provider."""

import re

import cv2
import pytesseract
import numpy as np

from models import ProviderResult


def _ocr_single(processed: np.ndarray, psm: int = 7) -> tuple:
    """Run OCR on a single preprocessed image."""
    config = f"--oem 3 --psm {psm} --dpi 300 -c tessedit_char_whitelist=0123456789.-"
    raw_text = pytesseract.image_to_string(processed, config=config).strip()

    # Get confidence
    data = pytesseract.image_to_data(processed, config=config, output_type=pytesseract.Output.DICT)
    confidences = [int(c) for c in data["conf"] if str(c).isdigit() and int(c) > 0]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0

    # Parse value - always return positive values (remove minus signs)
    value = None
    for pattern in [r"-?\d+\.\d+", r"-?\d+,\d+", r"-?\d+"]:
        match = re.search(pattern, raw_text)
        if match:
            try:
                value = abs(float(match.group().replace(",", ".")))
                break
            except ValueError:
                continue

    return value, raw_text, avg_confidence


def run(roi_frame, camera, provider_config, preprocess_fn):
    """Run Tesseract OCR with multiple preprocessing methods + inversions."""
    best_result = (None, "", 0)
    methods = ['auto', 'threshold', 'adaptive', 'invert'] if camera.preprocessing == 'auto' else [camera.preprocessing]
    psm_modes = [7, 8, 6, 13]

    for method in methods:
        processed = preprocess_fn(roi_frame, method)
        # Try both normal and inverted for each method
        variants = [processed, cv2.bitwise_not(processed)]
        for variant in variants:
            for psm in psm_modes:
                try:
                    value, raw_text, confidence = _ocr_single(variant, psm)
                    if value is not None and confidence > best_result[2]:
                        best_result = (value, raw_text, confidence)
                    if confidence > 90 and value is not None:
                        break
                except:
                    continue
            if best_result[2] > 90:
                break
        if best_result[2] > 90:
            break

    return ProviderResult(
        provider='tesseract',
        value=str(best_result[0]) if best_result[0] is not None else None,
        raw_text=best_result[1],
        confidence=best_result[2]
    )
