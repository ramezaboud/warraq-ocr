"""Tesseract engine: language handling, word extraction, line building."""
from __future__ import annotations

import logging
import re

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from . import config as cfg
from .models import OcrError
from .rapid import _BARCODE_JUNK, _BORDER_JUNK
from .reconcile import _centre_inside, _reconcile_numbers
from .tables import items_to_text as _items_to_text

log = logging.getLogger(__name__)


_LANG_RE = re.compile(r"^[a-z_]{3}(\+[a-z_]{3})*$")
_LANG_ALIASES = {"en": "eng", "ar": "ara", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "tr": "tur", "ru": "rus"}


def _tess_lang(language: str) -> str:
    parts = [_LANG_ALIASES.get(p.strip().lower(), p.strip().lower()) for p in re.split(r"[+,]", language) if p.strip()]
    lang = "+".join(parts) or "eng"
    if "eng" not in parts:
        lang += "+eng"
    installed = set(pytesseract.get_languages(config=""))
    if not _LANG_RE.match(lang) or not set(lang.split("+")) <= installed:
        raise OcrError(f"Language '{language}' is not installed. Available: {', '.join(sorted(installed - {'osd'}))}")
    return lang


def _tess_words(rgb: np.ndarray, lang: str, psm: str) -> list[dict]:
    d = pytesseract.image_to_data(rgb, lang=lang, config=f"--oem 1 --psm {psm}",
                                  output_type=Output.DICT, timeout=180)
    words = []
    for i, word in enumerate(d["text"]):
        word = (word or "").strip()
        clean = re.sub(r"[\u200e\u200f\u202a-\u202e]", "", word)    # bidi marks Tesseract adds in Arabic mode
        if clean.isascii():
            word = clean
        conf = float(d["conf"][i])
        if not word or conf < 0 or _BORDER_JUNK.fullmatch(word) or _BARCODE_JUNK.fullmatch(word):
            continue
        words.append({"x0": d["left"][i], "y0": d["top"][i], "x1": d["left"][i] + d["width"][i],
                      "y1": d["top"][i] + d["height"][i], "text": word, "conf": conf / 100,
                      "key": (d["block_num"][i], d["par_num"][i], d["line_num"][i])})
    return words


def _run_tesseract(img: np.ndarray, language: str, reconcile: bool = False) -> tuple[str, float, list]:
    lang = _tess_lang(language)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rtl = any(t in lang for t in ("ara", "fas", "heb", "urd"))
    words = _tess_words(rgb, lang, "3" if rtl else cfg.TESS_PSM)
    penalty = 1.0
    if rtl and reconcile and cfg.RECONCILE:
        words, replaced, unresolved, checked = _reconcile_numbers(img, words)
        log.debug("number check: %d phrases, %d corrected, %d unresolved", checked, replaced, unresolved)
        if checked >= 3 and unresolved:
            penalty = 1 - 0.5 * unresolved / checked   # engines disagree on numbers: lower confidence, human review
    if not rtl and cfg.TESS_PSM_EXTRA:
        # A second page mode finds cells the first one skips (e.g. a lone "5" in a narrow column).
        # Only confident words that do not overlap anything already found are added.
        extra = [w for w in _tess_words(rgb, lang, cfg.TESS_PSM_EXTRA) if w["conf"] >= 0.5 and not _centre_inside(w, words)]
        words += extra
    num = sum(w["conf"] * len(w["text"]) for w in words)
    den = sum(len(w["text"]) for w in words)
    boxes = [(w["x0"], w["y0"], w["x1"], w["y1"], w["text"]) for w in words]
    conf = (num / den if den else 0.0) * penalty
    if not rtl:
        # Left-to-right scripts: order words by position (row by row, columns separated by tabs).
        # Tesseract's own block order splits a table into "all names, then all prices".
        return _items_to_text([(w["x0"], w["y0"], w["x1"], w["y1"], w["text"]) for w in words]), conf, boxes
    lines: dict[tuple, list[str]] = {}
    for w in words:
        lines.setdefault(w["key"], []).append(w["text"])
    out, prev_block = [], None      # right-to-left scripts keep Tesseract's logical order
    for (block, par, _), ws in lines.items():
        if prev_block is not None and (block, par) != prev_block:
            out.append("")
        out.append(" ".join(ws))
        prev_block = (block, par)
    return "\n".join(out), conf, boxes
