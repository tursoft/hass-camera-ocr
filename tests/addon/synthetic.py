"""Synthetic 7-segment display images for OCR tests.

Renders digits with the same segment numbering the recogniser in
``ocr_providers/opencv_segments.py`` uses, so tests never need real camera frames:

    0 = top, 1 = top-left, 2 = top-right, 3 = middle,
    4 = bottom-left, 5 = bottom-right, 6 = bottom
"""

from __future__ import annotations

import cv2
import numpy as np

DIGIT_SEGMENTS: dict[str, tuple[int, ...]] = {
    "0": (0, 1, 2, 4, 5, 6),
    "1": (2, 5),
    "2": (0, 2, 3, 4, 6),
    "3": (0, 2, 3, 5, 6),
    "4": (1, 2, 3, 5),
    "5": (0, 1, 3, 5, 6),
    "6": (0, 1, 3, 4, 5, 6),
    "7": (0, 2, 5),
    "8": (0, 1, 2, 3, 4, 5, 6),
    "9": (0, 1, 2, 3, 5, 6),
}


def _segment_rects(x: int, y: int, w: int, h: int, t: int, gap: int) -> dict[int, tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) for each segment of a digit cell at (x, y, w, h)."""
    mid = y + h // 2
    return {
        0: (x + gap, y, x + w - gap, y + t),
        1: (x, y + gap, x + t, mid - gap),
        2: (x + w - t, y + gap, x + w, mid - gap),
        3: (x + gap, mid - t // 2, x + w - gap, mid + t // 2),
        4: (x, mid + gap, x + t, y + h - gap),
        5: (x + w - t, mid + gap, x + w, y + h - gap),
        6: (x + gap, y + h - t, x + w - gap, y + h),
    }


def draw_digit(canvas: np.ndarray, digit: str, x: int, y: int, w: int, h: int,
               thickness: int, color: int, gap: int = 0) -> None:
    """Draw one 7-segment digit into ``canvas`` (in place)."""
    rects = _segment_rects(x, y, w, h, thickness, gap)
    for seg in DIGIT_SEGMENTS[digit]:
        x1, y1, x2, y2 = rects[seg]
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, thickness=-1)


def render_display(text: str, *, digit_w: int = 60, digit_h: int = 110, thickness: int = 12,
                   spacing: int = 22, margin: int = 24, fg: int = 255, bg: int = 0,
                   gap: int = 0, degree_c: bool = False) -> np.ndarray:
    """Render ``text`` (digits and '.') as a grayscale 7-segment display.

    ``degree_c`` appends a small raised degree ring and a small "C", like the
    "58 °C" read-out on a combi boiler, to check that unit glyphs are not read as digits.
    """
    digits = [c for c in text if c != "."]
    extra = int(digit_w * 1.4) if degree_c else 0
    width = 2 * margin + len(digits) * digit_w + max(0, len(digits) - 1) * spacing + extra
    height = 2 * margin + digit_h
    canvas = np.full((height, width), bg, dtype=np.uint8)

    x = margin
    for i, ch in enumerate(text):
        if ch == ".":
            # decimal point: small square at the bottom, in the gap after the previous digit
            px = x - spacing // 2 - thickness // 2
            py = margin + digit_h - thickness
            cv2.rectangle(canvas, (px, py), (px + thickness - 1, py + thickness - 1), fg, -1)
            continue
        draw_digit(canvas, ch, x, margin, digit_w, digit_h, thickness, fg, gap)
        x += digit_w + spacing

    if degree_c:
        ring_r = max(4, digit_h // 12)
        cx, cy = x + ring_r, margin + ring_r + 2
        cv2.circle(canvas, (cx, cy), ring_r, fg, thickness=max(2, thickness // 4))
        # small "C" in the upper half, about 45% of the digit height
        cw, ch_ = int(digit_w * 0.55), int(digit_h * 0.45)
        c_x, c_y, t = cx + ring_r + 6, margin, max(3, thickness // 2)
        cv2.rectangle(canvas, (c_x, c_y), (c_x + cw, c_y + t), fg, -1)
        cv2.rectangle(canvas, (c_x, c_y), (c_x + t, c_y + ch_), fg, -1)
        cv2.rectangle(canvas, (c_x, c_y + ch_ - t), (c_x + cw, c_y + ch_), fg, -1)
    return canvas


def render_boiler_frame(text: str = "58", *, size: tuple[int, int] = (1192, 630),
                        lcd_roi: tuple[int, int, int, int] = (578, 108, 86, 50),
                        noise: float = 6.0, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Build a BGR frame resembling an IR night view of a combi boiler.

    The layout mirrors the reference screenshot: grey wall, black control
    panel, a small bright backlit LCD with dark digits followed by "°C", and a
    burned-in "2026-12-13 02:09:35" timestamp in the top-left corner whose digits
    must not leak into the reading.

    Returns ``(frame, roi)`` where ``roi`` is the LCD window as ``{x, y, width, height}``.
    """
    w, h = size
    rng = np.random.default_rng(seed)
    frame = np.full((h, w), 150, dtype=np.uint8)
    cv2.rectangle(frame, (240, 0), (880, 300), 225, -1)        # boiler body
    cv2.rectangle(frame, (430, 30), (785, 225), 20, -1)        # black control panel

    x, y, rw, rh = lcd_roi
    lcd = render_display(text, digit_w=40, digit_h=74, thickness=9, spacing=14,
                         margin=10, fg=30, bg=200, degree_c=True)
    lcd = cv2.resize(lcd, (rw, rh), interpolation=cv2.INTER_AREA)
    frame[y:y + rh, x:x + rw] = lcd

    cv2.putText(frame, "2026-12-13 02:09:35", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 2)
    cv2.putText(frame, "Kombi", (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 2)

    if noise:
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), {"x": x, "y": y, "width": rw, "height": rh}
