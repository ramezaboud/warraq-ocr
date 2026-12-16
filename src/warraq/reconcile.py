"""Arabic / mixed pages: Tesseract reads them alone, so Latin words with digits (container numbers, ids, amounts)
are re-read by RapidOCR and only replaced when it is clearly better."""
from __future__ import annotations

import logging
import re
import time

import numpy as np
from rapidfuzz import fuzz

from . import config as cfg
from .rapid import _RAPID_KW, _get_rapid, _rapid_lock, _rescue_line

log = logging.getLogger(__name__)


def _centre_inside(w: dict, others: list[dict], pad: int = 3) -> bool:
    cx, cy = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
    return any(o["x0"] - pad <= cx <= o["x1"] + pad and o["y0"] - pad <= cy <= o["y1"] + pad for o in others)


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def _reconcile_numbers(img: np.ndarray, words: list[dict]) -> tuple[list[dict], int, int, int]:
    """Arabic/mixed pages are read by Tesseract only (RapidOCR cannot read Arabic), so nothing would catch a
    wrong digit in a container number, tax id or amount. Every run of Latin words that contains digits is
    re-read from a tight crop by RapidOCR (good at Latin + digits). When it is clearly more sure and the two
    readings are similar, its reading replaces Tesseract's. Returns (words, replaced, unresolved, checked)."""
    if not words:
        return words, 0, 0, 0
    med = max(sorted(w["y1"] - w["y0"] for w in words)[len(words) // 2], 1)
    rows: list[list] = []
    for w in sorted(words, key=lambda w: ((w["y0"] + w["y1"]) / 2, w["x0"])):
        yc = (w["y0"] + w["y1"]) / 2
        if rows and abs(yc - rows[-1][0]) <= 0.6 * med:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    phrases: list[list[dict]] = []
    for _, ws in rows:
        run: list[dict] = []
        for w in sorted(ws, key=lambda w: w["x0"]):
            latin = all(ord(c) < 128 for c in w["text"])
            if latin and (not run or w["x0"] - run[-1]["x1"] <= 0.8 * med):
                run.append(w)
                continue
            if run:
                phrases.append(run)
            run = [w] if latin else []
        if run:
            phrases.append(run)
    phrases = [r for r in phrases if sum(c.isdigit() for w in r for c in w["text"]) >= 3]
    started = time.monotonic()
    replaced = unresolved = checked = 0
    dropped: set[int] = set()
    for run in phrases:
        if checked >= cfg.RECONCILE_MAX or time.monotonic() - started > cfg.RECONCILE_BUDGET_S:
            break
        mine = " ".join(w["text"] for w in run)
        box = [[min(w["x0"] for w in run), min(w["y0"] for w in run)],
               [max(w["x1"] for w in run), max(w["y1"] for w in run)]]
        try:
            other, score = _rescue_line(img, box, "", 0.0, pad_ratio=0.1)
        except Exception:  # noqa: BLE001 - a failed re-read must never break the page
            continue
        checked += 1
        other = other.strip(" |_-:;,")
        a, b = _norm_alnum(mine), _norm_alnum(other)
        if not b:
            continue
        if a == b:
            # same digits, different punctuation: for a plain number the decimal point / thousands separator matters
            if len(run) == 1 and sum(c.isdigit() for c in a) >= 0.7 * len(a) and score >= 0.7 and mine != other:
                run[0].update(text=other, conf=max(run[0]["conf"], score))
                replaced += 1
            continue
        mine_conf = (sum(w["conf"] * len(w["text"]) for w in run) / max(sum(len(w["text"]) for w in run), 1))
        # RapidOCR must be clearly more sure than Tesseract was: a wrong replacement is worse than no replacement
        # (it inserted a digit into an e-mail address that Tesseract had right). E-mails/URLs are never replaced.
        if score >= 0.75 and score >= mine_conf + 0.04 and fuzz.ratio(a, b) >= 60 and "@" not in mine + other:
            first = run[0]
            first.update(text=other, x1=max(w["x1"] for w in run), y0=min(w["y0"] for w in run),
                         y1=max(w["y1"] for w in run), conf=max(first["conf"], score))
            dropped.update(id(w) for w in run[1:])
            replaced += 1
        elif score >= 0.5:
            unresolved += 1          # RapidOCR is fairly sure and disagrees, but not sure enough to trust
    words = [w for w in words if id(w) not in dropped]
    words, added = _add_missed_numbers(img, words)
    return words, replaced + added, unresolved, checked


def _add_missed_numbers(img: np.ndarray, words: list[dict]) -> tuple[list[dict], int]:
    """Tesseract (Arabic model) sometimes skips a number that sits next to Arabic words ("12000 كيلو جرام").
    RapidOCR reads the page once; numeric tokens it finds that are NOT already in the text (not even
    approximately) are added to the row they sit on."""
    try:
        with _rapid_lock:
            result, _ = _get_rapid()(img, **_RAPID_KW)
    except Exception:  # noqa: BLE001
        return words, 0
    if not result or not words:
        return words, 0
    have = re.sub(r"\D", "", " ".join(w["text"] for w in words))
    med = max(sorted(w["y1"] - w["y0"] for w in words)[len(words) // 2], 1)
    added = 0
    for box, text, score in result:
        if float(score) < 0.6:
            continue
        for tok in re.findall(r"(?<!\d)\d[\d.,/:-]*\d(?!\d)", str(text)):
            digits = re.sub(r"\D", "", tok)
            if len(digits) < 4 or fuzz.partial_ratio(digits, have) >= 80:
                continue
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            yc = (min(ys) + max(ys)) / 2
            near = min(words, key=lambda w: abs((w["y0"] + w["y1"]) / 2 - yc))
            key = near["key"] if abs((near["y0"] + near["y1"]) / 2 - yc) <= 0.6 * med else ("rapid", added)
            words.append({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys), "text": tok,
                          "conf": float(score), "key": key})
            have += digits
            added += 1
    return words, added
