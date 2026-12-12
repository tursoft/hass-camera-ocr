"""OpenCV 7-segment display digit recognition."""

import re

import cv2
import numpy as np

# 7-segment layout:
#    _      <- segment 0 (top horizontal)
#   |_|     <- segments 1 (top-left), 2 (top-right), 3 (middle horizontal)
#   |_|     <- segments 4 (bottom-left), 5 (bottom-right), 6 (bottom horizontal)
SEGMENT_TO_DIGIT = {
    (0, 1, 2, 4, 5, 6): '0',
    (2, 5): '1',
    (0, 2, 3, 4, 6): '2',
    (0, 2, 3, 5, 6): '3',
    (1, 2, 3, 5): '4',
    (0, 1, 3, 5, 6): '5',
    (0, 1, 3, 4, 5, 6): '6',
    (0, 2, 5): '7',
    (0, 1, 2, 3, 4, 5, 6): '8',
    (0, 1, 2, 3, 5, 6): '9',
}

# Sampling window per segment as (y_start, y_end, x_start, x_end) fractions of the digit box.
# Horizontal windows stay in the middle third and vertical windows stay away from the corners,
# so a thick neighbouring stroke (common on small, upscaled displays) does not bleed into the
# window of an unlit segment and turn a "0" into an "8".
SEGMENT_REGIONS = {
    0: (0.00, 0.14, 0.30, 0.70),
    1: (0.15, 0.38, 0.00, 0.25),
    2: (0.15, 0.38, 0.75, 1.00),
    3: (0.43, 0.57, 0.30, 0.70),
    4: (0.62, 0.85, 0.00, 0.25),
    5: (0.62, 0.85, 0.75, 1.00),
    6: (0.86, 1.00, 0.30, 0.70),
}

DENSITY_THRESHOLD = 0.35     # share of a window that must be lit for the segment to count as on
MAX_FUZZY_DISTANCE = 1       # segments that may differ from a known digit before giving up
MIN_DIGIT_HEIGHT = 0.25      # of the image height
DIGIT_HEIGHT_RATIO = 0.70    # of the tallest digit; shorter glyphs (the "C" of "°C") are not digits
ONE_WIDTH_RATIO = 0.50       # narrower than this share of a normal digit means a "1"
ONE_MAX_ASPECT = 0.30        # w/h of a "1" when there is no other digit to compare with


def _binarize(image: np.ndarray) -> np.ndarray:
    """Otsu threshold with the digits made white.

    Segment strokes always cover less of a display than its background, so when most of the
    image is white the polarity is flipped. Without this, the holes inside dark digits on a
    bright LCD read as a confident "0" (the two holes of an "8" form exactly that pattern).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
    return binary


def _find_display_window(gray: np.ndarray):
    """Return (x, y, w, h) of a display window inside the image, or None.

    When the ROI is drawn a little loosely around an LCD, it contains the dark panel around
    the bright display. The window is a solid blob, wider than tall (it holds two or more
    digits), not touching the image border, with digit-height holes in it (the digits).
    """
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    img_h, img_w = otsu.shape[:2]
    for binary in (otsu, cv2.bitwise_not(otsu)):
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if x == 0 or y == 0 or x + w >= img_w or y + h >= img_h:
                continue
            if w * h < 0.20 * img_h * img_w or w < h or area < 0.5 * w * h:
                continue
            inner = cv2.bitwise_not(binary[y:y + h, x:x + w])
            n, _, hole_stats, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
            if any(hole_stats[j][3] >= 0.4 * h for j in range(1, n)):
                return x, y, w, h
    return None


def _components(binary: np.ndarray) -> list:
    """Bounding boxes (x, y, w, h) of white blobs that do not touch the image border.

    Digits never touch the border of a (padded) ROI; whatever does is background, a bezel
    or a compression artefact at the edge, and would otherwise merge with a digit.
    """
    img_h, img_w = binary.shape[:2]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 4:
            continue
        if x == 0 or y == 0 or x + w >= img_w or y + h >= img_h:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _group_columns(strokes: list) -> list:
    """Merge strokes whose x-ranges overlap: separate LCD segments of one digit become one box.

    A small tolerance (a tenth of the longest stroke) bridges the hairline gaps between the
    segments of LCD digits; it stays well below the spacing between two digits.
    """
    if not strokes:
        return []
    tolerance = 0.10 * max(max(w, h) for _, _, w, h in strokes)
    columns = []
    for x, y, w, h in sorted(strokes):
        if columns:
            cx, cy, cw, ch = columns[-1]
            if x <= cx + cw + tolerance:  # overlaps (or nearly touches) the current column
                x2, y2 = max(cx + cw, x + w), max(cy + ch, y + h)
                nx, ny = min(cx, x), min(cy, y)
                columns[-1] = (nx, ny, x2 - nx, y2 - ny)
                continue
        columns.append((x, y, w, h))
    return columns


def _read_segments(binary: np.ndarray, box: tuple) -> tuple:
    """Return (digit_or_?, confidence) from the lit segments inside ``box``."""
    bx, by, bw, bh = box
    digit_roi = binary[by:by + bh, bx:bx + bw]
    densities = []
    for seg_id in range(7):
        y1r, y2r, x1r, x2r = SEGMENT_REGIONS[seg_id]
        y1, y2 = int(y1r * bh), max(int(y1r * bh) + 1, int(y2r * bh))
        x1, x2 = int(x1r * bw), max(int(x1r * bw) + 1, int(x2r * bw))
        region = digit_roi[y1:y2, x1:x2]
        densities.append(float(np.mean(region)) / 255.0 if region.size else 0.0)

    active = tuple(s for s in range(7) if densities[s] > DENSITY_THRESHOLD)
    digit = SEGMENT_TO_DIGIT.get(active)
    if digit is not None:
        on = [densities[s] for s in active]
        off = [densities[s] for s in range(7) if s not in active]
        separation = (np.mean(on) if on else 0) - (np.mean(off) if off else 0)
        return digit, float(min(max(separation * 100, 30), 100))

    best_digit, best_distance = None, 8
    for known, d in SEGMENT_TO_DIGIT.items():
        distance = len(set(known).symmetric_difference(active))
        if distance < best_distance:
            best_digit, best_distance = d, distance
    if best_digit is not None and best_distance <= MAX_FUZZY_DISTANCE:
        return best_digit, 40.0
    return '?', 0.0


def recognize_7segment_digits(image: np.ndarray) -> tuple:
    """Recognize digits from a 7-segment display.

    Finds digit-sized blobs (merging the separate segments of LCD digits), reads each digit
    from the lit segments, recognises a narrow "1" by its width, ignores smaller glyphs such
    as the "°C" unit, and places decimal points found on the baseline.

    Args:
        image: Binary or grayscale image; white digits on a black background are read.

    Returns:
        Tuple of (value_string_or_None, raw_text, confidence_0_to_100). The value is None
        when any digit is unreadable, so a misread never becomes a plausible-looking number.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    if gray.size == 0:
        return None, '', 0
    window = _find_display_window(gray)
    if window is not None:
        wx, wy, ww, wh = window
        # 1px inset so the window's own edge is not part of the crop
        gray = gray[wy + 1:wy + wh - 1, wx + 1:wx + ww - 1]
        gray = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_REPLICATE)

    binary = _binarize(gray)
    img_h, img_w = binary.shape[:2]
    if img_h == 0 or img_w == 0:
        return None, '', 0

    blobs = _components(binary)
    strokes = [b for b in blobs if max(b[2], b[3]) >= 0.08 * img_h]
    columns = [c for c in _group_columns(strokes)
               if MIN_DIGIT_HEIGHT * img_h <= c[3] <= 0.98 * img_h and c[2] <= 1.0 * c[3]]
    if not columns:
        return None, '', 0

    tallest = max(c[3] for c in columns)
    digits = [c for c in columns if c[3] >= DIGIT_HEIGHT_RATIO * tallest]

    wide = [c[2] for c in digits if c[2] / c[3] >= 0.40]
    ref_width = float(np.median(wide)) if wide else None

    chars, confidences = [], []
    for box in digits:
        _, _, w, h = box
        is_one = w < ONE_WIDTH_RATIO * ref_width if ref_width else w / h < ONE_MAX_ASPECT
        if is_one:
            fill = float(np.mean(binary[box[1]:box[1] + h, box[0]:box[0] + w])) / 255.0
            chars.append('1')
            confidences.append(min(max(fill * 100, 30), 100))
        else:
            digit, conf = _read_segments(binary, box)
            chars.append(digit)
            confidences.append(conf)

    # Decimal points: small, roughly square blobs on the digit baseline (this also rejects
    # the raised degree sign and stray noise between digits).
    row_top = min(d[1] for d in digits)
    row_bottom = max(d[1] + d[3] for d in digits)
    row_h = float(np.median([d[3] for d in digits]))
    first_left = digits[0][0]
    last_right = digits[-1][0] + digits[-1][2]
    in_digit = [(d[0], d[1], d[0] + d[2], d[1] + d[3]) for d in digits]
    insert_at = set()
    for x, y, w, h in blobs:
        cx, cy = x + w / 2, y + h / 2
        if any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in in_digit):
            continue
        if not (0.05 * row_h <= min(w, h) and max(w, h) <= 0.30 * row_h and 0.4 <= w / h <= 2.5):
            continue
        if not (row_top + 0.70 * (row_bottom - row_top) <= cy <= row_bottom + 0.10 * row_h):
            continue
        if not (first_left < cx < last_right + 0.5 * row_h):
            continue
        index = sum(1 for d in digits if d[0] + d[2] / 2 < cx)
        if 0 < index < len(chars):
            insert_at.add(index)

    result_chars = list(chars)
    for pos in sorted(insert_at, reverse=True):
        result_chars.insert(pos, '.')
    raw_text = ''.join(result_chars)

    value = None
    if '?' not in raw_text:
        match = re.search(r'\d+(?:\.\d+)?', raw_text)
        value = match.group() if match else None

    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
    return value, raw_text, avg_confidence
