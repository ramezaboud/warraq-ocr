"""Page-level quality signals that engine confidence alone cannot give."""
from __future__ import annotations

import re

import cv2
import numpy as np



def _ink_coverage(img: np.ndarray, boxes: list) -> float:
    """Share of the page's TEXT-SIZED dark ink that lies inside a recognised box. The engines'
    confidence only describes what they READ; this exposes what they MISSED (lost lines, stamps).
    Big blobs (photos, logos, barcodes) are not text, so they are not counted against the page."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = 1200 / max(gray.shape)
    if f < 1:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    else:
        f = 1.0
    ink = (cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).astype(np.uint8)
    H, W = ink.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = (stats[1:, cv2.CC_STAT_HEIGHT] <= 0.07 * H) & (stats[1:, cv2.CC_STAT_WIDTH] <= 0.35 * W)
    ink = keep[labels]
    total = int(ink.sum())
    if total < 50:          # nothing text-like on the page
        return 1.0
    mask = np.zeros(ink.shape, np.uint8)
    for b in boxes:
        x0, y0, x1, y1 = b[:4]
        cv2.rectangle(mask, (int(x0 * f) - 2, int(y0 * f) - 2), (int(x1 * f) + 2, int(y1 * f) + 2), 1, -1)
    return float((ink & (mask > 0)).sum()) / total


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()
