"""RapidOCR (PP-OCR on ONNX Runtime): full-page reading and tight-crop re-reads of weak lines."""
from __future__ import annotations

import logging
import os
import re
import threading
import time

import cv2
import numpy as np

from . import config as cfg
from .tables import items_to_text as _items_to_text

log = logging.getLogger(__name__)

_rapid = None
_rapid_lock = threading.Lock()
# RapidOCR resets box_thresh / unclip_ratio / text_score to its defaults (0.5 / 1.6 / 0.5)
# PERMANENTLY after any call that passes kwargs. Passing them on EVERY call keeps results
# deterministic: text_score=0 so weak lines are returned (and rescued) instead of silently dropped.
_BORDER_JUNK = re.compile(r"[|¦_~—–=\[\]{}()§•·¶]+")   # table-border fragments read as words
_BARCODE_JUNK = re.compile(r"[|¦اإأآل]{5,}")   # barcodes are read as rows of bars / alef / lam
_RAPID_KW = {"box_thresh": 0.5, "unclip_ratio": 1.6, "text_score": 0.0}


def _get_rapid():
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR
        _rapid = RapidOCR(max_side_len=int(os.getenv("OCR_RAPID_MAX_SIDE", "3200")), text_score=0.0)
    return _rapid


def _rec_only(crop: np.ndarray) -> tuple[str, float]:
    """Recognise one already-cropped text line (no detection)."""
    out = _get_rapid()(crop, use_det=False, use_cls=False, use_rec=True, **_RAPID_KW)
    res = out[0] if out else None
    if not res:
        return "", 0.0
    return str(res[0][1]).strip(), float(res[0][2])


def _rescue_line(img: np.ndarray, box, text: str, score: float, force: bool = False,
                 pad_ratio: float = 0.25) -> tuple[str, float]:
    """The detector is reliable but the recogniser can garble long lines (it returns
    low-score nonsense). Re-read the line from a tight crop at a few heights and keep the best."""
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    h = max(ys) - min(ys)
    pad = max(6 if pad_ratio >= 0.25 else 3, int(pad_ratio * h))
    H, W = img.shape[:2]
    x0, x1 = max(int(min(xs)) - pad, 0), min(int(max(xs)) + pad, W)
    y0, y1 = max(int(min(ys)) - pad, 0), min(int(max(ys)) + pad, H)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return text, score
    best = (text, score)
    ch = crop.shape[0]
    for target in (None, 32, 48):
        c = crop
        if target:
            f = target / ch
            c = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        try:
            t, sc = _rec_only(c)
        except Exception:  # noqa: BLE001 - a failed retry must never break the page
            continue
        if t and sc > best[1]:
            best = (t, sc)
        if best[1] >= cfg.RESCUE_BELOW and not force:
            break
    return best


def _run_rapid(img: np.ndarray) -> tuple[str, float, list]:
    with _rapid_lock:
        started = time.monotonic()
        deadline = started + cfg.RAPID_BUDGET_S      # a page must never run into the caller's HTTP timeout
        result, _ = _get_rapid()(img, **_RAPID_KW)
        if not result:
            return "", 0.0, []
        boxes, rescues = [], 0
        for box, text, score in result:
            text, score = (text or "").strip(), float(score)
            if score < cfg.RESCUE_BELOW and rescues < cfg.MAX_RESCUES and time.monotonic() < deadline:
                rescues += 1
                text, score = _rescue_line(img, box, text, score)
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            boxes.append({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys), "text": text, "score": score})
        boxes = _merge_overlaps(img, boxes, deadline)
    items, num, den = [], 0.0, 0
    for b in boxes:
        n = max(len(b["text"]), 1)
        num += b["score"] * n         # dropped weak lines still count against page confidence
        den += n
        if b["text"] and b["score"] >= cfg.DROP_BELOW:
            items.append((b["x0"], b["y0"], b["x1"], b["y1"], b["text"]))
    return _items_to_text(items), (num / den if den else 0.0), items


def _merge_overlaps(img: np.ndarray, boxes: list[dict], deadline: float | None = None) -> list[dict]:
    """The detector sometimes splits one line into two boxes that overlap by a few pixels, so the
    overlapped characters are read twice ("8544.42 | 2 500 pcs"). Re-read the union as ONE line."""
    boxes = sorted(boxes, key=lambda b: ((b["y0"] + b["y1"]) / 2, b["x0"]))
    out: list[dict] = []
    for b in boxes:
        prev = out[-1] if out else None
        if prev:
            hh = min(prev["y1"] - prev["y0"], b["y1"] - b["y0"])
            same_line = abs((prev["y0"] + prev["y1"]) / 2 - (b["y0"] + b["y1"]) / 2) <= 0.6 * hh
            if (same_line and b["x0"] < prev["x1"] - 2 and b["x1"] > prev["x1"]
                    and (deadline is None or time.monotonic() < deadline)):
                box = [[min(prev["x0"], b["x0"]), min(prev["y0"], b["y0"])],
                       [max(prev["x1"], b["x1"]), max(prev["y1"], b["y1"])]]
                t, sc = _rescue_line(img, box, "", 0.0, force=True)
                if t and sc >= min(prev["score"], b["score"]):
                    prev.update(x1=max(prev["x1"], b["x1"]), y0=min(prev["y0"], b["y0"]),
                                y1=max(prev["y1"], b["y1"]), text=t, score=sc)
                    continue
        out.append(dict(b))
    return out
