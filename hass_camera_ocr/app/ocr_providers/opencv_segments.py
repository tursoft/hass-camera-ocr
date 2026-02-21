"""OpenCV 7-segment display digit recognition."""

import re

import cv2
import numpy as np


def recognize_7segment_digits(image: np.ndarray) -> tuple:
    """Recognize digits from a 7-segment display using OpenCV contour detection.

    Detects digit bounding boxes via contour analysis, checks pixel density in
    7 segment zones of each digit, and maps active segment patterns to digits 0-9.
    Includes decimal point detection and fuzzy matching for noisy images.

    Args:
        image: Preprocessed binary image (white digits on black background preferred)

    Returns:
        Tuple of (value_string_or_None, raw_text, confidence_0_to_100)
    """
    # Ensure binary image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find external contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = binary.shape[:2]
    if img_h == 0 or img_w == 0:
        return None, '', 0

    # Filter contours to digit-sized bounding boxes
    min_digit_h = img_h * 0.25
    max_digit_h = img_h * 0.95
    min_digit_w = img_w * 0.02
    max_digit_w = img_w * 0.40

    digit_boxes = []
    dot_boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w == 0 or h == 0:
            continue
        aspect = w / h

        # Check if this is a digit-sized contour
        if min_digit_h <= h <= max_digit_h and min_digit_w <= w <= max_digit_w and 0.15 <= aspect <= 0.85:
            digit_boxes.append((x, y, w, h))
        # Check if this is a decimal point (small, roughly square)
        elif h < min_digit_h and w < img_w * 0.08 and h < img_h * 0.15 and 0.5 <= aspect <= 2.0:
            if w >= img_w * 0.01 and h >= img_h * 0.01:
                dot_boxes.append((x, y, w, h))

    if not digit_boxes:
        return None, '', 0

    # Sort digit boxes left to right
    digit_boxes.sort(key=lambda b: b[0])

    # 7-segment layout:
    #    _      <- segment 0 (top horizontal)
    #   |_|     <- segments 1 (top-left), 2 (top-right), 3 (middle horizontal)
    #   |_|     <- segments 4 (bottom-left), 5 (bottom-right), 6 (bottom horizontal)
    #
    # Each region defined as (y_start_ratio, y_end_ratio, x_start_ratio, x_end_ratio)
    SEGMENT_REGIONS = {
        0: (0.00, 0.15, 0.15, 0.85),  # Top horizontal
        1: (0.05, 0.45, 0.00, 0.25),  # Top-left vertical
        2: (0.05, 0.45, 0.75, 1.00),  # Top-right vertical
        3: (0.40, 0.60, 0.15, 0.85),  # Middle horizontal
        4: (0.55, 0.95, 0.00, 0.25),  # Bottom-left vertical
        5: (0.55, 0.95, 0.75, 1.00),  # Bottom-right vertical
        6: (0.85, 1.00, 0.15, 0.85),  # Bottom horizontal
    }

    # Mapping of active segment tuples to digit characters
    SEGMENT_TO_DIGIT = {
        (0, 1, 2, 4, 5, 6):    '0',
        (2, 5):                  '1',
        (0, 2, 3, 4, 6):        '2',
        (0, 2, 3, 5, 6):        '3',
        (1, 2, 3, 5):           '4',
        (0, 1, 3, 5, 6):        '5',
        (0, 1, 3, 4, 5, 6):     '6',
        (0, 2, 5):              '7',
        (0, 1, 2, 3, 4, 5, 6):  '8',
        (0, 1, 2, 3, 5, 6):     '9',
    }

    DENSITY_THRESHOLD = 0.25  # 25% of region must be white to count as active

    recognized_digits = []
    segment_confidences = []

    for (bx, by, bw, bh) in digit_boxes:
        digit_roi = binary[by:by+bh, bx:bx+bw]
        active_segments = []
        seg_densities = []

        for seg_id in range(7):
            y1r, y2r, x1r, x2r = SEGMENT_REGIONS[seg_id]
            y1 = max(0, int(y1r * bh))
            y2 = min(bh, int(y2r * bh))
            x1 = max(0, int(x1r * bw))
            x2 = min(bw, int(x2r * bw))

            if y2 <= y1 or x2 <= x1:
                seg_densities.append(0)
                continue

            region = digit_roi[y1:y2, x1:x2]
            density = np.mean(region) / 255.0
            seg_densities.append(density)

            if density > DENSITY_THRESHOLD:
                active_segments.append(seg_id)

        active_tuple = tuple(sorted(active_segments))

        # Try exact match first
        digit = SEGMENT_TO_DIGIT.get(active_tuple)

        if digit is not None:
            # Confidence based on separation between on/off segment densities
            on_densities = [seg_densities[s] for s in active_segments]
            off_segments = [s for s in range(7) if s not in active_segments]
            off_densities = [seg_densities[s] for s in off_segments]
            avg_on = np.mean(on_densities) if on_densities else 0
            avg_off = np.mean(off_densities) if off_densities else 0
            separation = avg_on - avg_off
            segment_confidences.append(min(max(separation * 100, 30), 100))
            recognized_digits.append(digit)
        else:
            # Fuzzy match: find closest digit by Hamming distance
            best_digit = None
            best_distance = 8
            for known_segs, d in SEGMENT_TO_DIGIT.items():
                distance = len(set(known_segs).symmetric_difference(set(active_segments)))
                if distance < best_distance:
                    best_distance = distance
                    best_digit = d

            if best_digit is not None and best_distance <= 2:
                recognized_digits.append(best_digit)
                segment_confidences.append(max(50 - best_distance * 15, 10))
            else:
                recognized_digits.append('?')
                segment_confidences.append(0)

    raw_digits = ''.join(recognized_digits)

    # Insert decimal points at correct spatial positions
    if dot_boxes and digit_boxes:
        result_chars = list(raw_digits)
        dot_positions = []
        for (dx, dy, dw, dh) in dot_boxes:
            dot_cx = dx + dw // 2
            insert_after = -1
            for i, (bx, by, bw, bh) in enumerate(digit_boxes):
                digit_right = bx + bw
                if bx <= dot_cx <= digit_right + bw * 0.5:
                    insert_after = i
            if 0 <= insert_after < len(result_chars):
                dot_positions.append(insert_after + 1)

        # Insert from right to left to maintain correct indices
        for pos in sorted(set(dot_positions), reverse=True):
            if pos <= len(result_chars):
                result_chars.insert(pos, '.')

        raw_text = ''.join(result_chars)
    else:
        raw_text = raw_digits

    # Extract numeric value from raw text
    clean_text = raw_text.replace('?', '')
    numbers = re.findall(r'\d+\.?\d*', clean_text)
    value = numbers[0] if numbers else None

    avg_confidence = sum(segment_confidences) / len(segment_confidences) if segment_confidences else 0

    return value, raw_text, avg_confidence
