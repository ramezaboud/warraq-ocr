"""Page preparation: colour handling, size, orientation, deskew, shadow/background flattening, table-line detection."""
from __future__ import annotations


import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from pytesseract import Output

from . import config as cfg

Image.MAX_IMAGE_PIXELS = 100_000_000  # decompression-bomb guard


def _pil_to_bgr(pil: Image.Image) -> np.ndarray:
    pil = ImageOps.exif_transpose(pil)
    if pil.mode in ("I;16", "I;16B", "I", "F"):
        arr = np.asarray(pil, dtype=np.float64)
        span = max(float(arr.max() - arr.min()), 1.0)
        pil = Image.fromarray(((arr - arr.min()) / span * 255).astype(np.uint8))
    if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
        pil = pil.convert("RGBA")
        bg = Image.new("RGBA", pil.size, (255, 255, 255, 255))
        bg.alpha_composite(pil)
        pil = bg
    pil = pil.convert("RGB")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _fit_size(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side < cfg.MIN_SIDE:
        scale = min(2000 / long_side, 3.0)
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if long_side > cfg.MAX_SIDE:
        scale = cfg.MAX_SIDE / long_side
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def _rotate_bound(img: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _estimate_skew(gray: np.ndarray) -> float:
    """Angle (degrees) that makes text rows sharpest (projection-profile method)."""
    h, w = gray.shape
    scale = 900 / max(h, w)
    small = cv2.resize(gray, (max(int(w * scale), 1), max(int(h * scale), 1)),
                       interpolation=cv2.INTER_AREA) if scale < 1 else gray
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    def score(a: float) -> float:
        return float(np.var(_rotate_bound(bw, a, 0).sum(axis=1)))

    coarse = np.arange(-10, 10.01, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = max(fine, key=score)
    if abs(best) < 0.4 or score(best) < score(0.0) * 1.03:
        return 0.0
    return float(best)


def _fix_orientation(img: np.ndarray) -> np.ndarray:
    """Rotate 90/180/270 pages upright using Tesseract OSD (only if confident)."""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = 1400 / max(gray.shape)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        osd = pytesseract.image_to_osd(gray, config="--psm 0", output_type=Output.DICT, timeout=30)
        rot, conf = int(osd.get("rotate", 0)), float(osd.get("orientation_conf", 0))
    except Exception:  # OSD fails on sparse pages - not fatal
        return img
    if conf < 2.0 or rot not in (90, 180, 270):
        return img
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot]
    return cv2.rotate(img, code)


def _detect_script(img: np.ndarray) -> str:
    """Dominant script by Tesseract OSD ("Arabic", "Latin", ...), or "" when it cannot tell."""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = 1400 / max(gray.shape)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        osd = pytesseract.image_to_osd(gray, config="--psm 0", output_type=Output.DICT, timeout=30)
        return str(osd.get("script", "")) if float(osd.get("script_conf", 0)) >= 2.0 else ""
    except Exception:  # noqa: BLE001 - OSD fails on sparse pages
        return ""


def _flatten_background(img: np.ndarray) -> np.ndarray:
    """Remove uneven lighting / shadows (phone photos, scanner edges): estimate the paper
    background with a large morphological close, then divide it out."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(31, (min(gray.shape) // 20) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR)


def _invert_dark_bands(gray: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Table headers are often light text on a dark fill; Tesseract cannot read that. Find wide, short,
    SOLID dark rectangles and invert them so the text becomes dark on light. A band has full-width rows
    of solid dark (its padding above/below the text); bold dark text never does."""
    h, w = gray.shape
    dark_raw = gray < 110
    closed = cv2.morphologyEx(dark_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    out = gray.copy()
    rects: list[tuple[int, int, int, int]] = []
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 0.12 * w or not (22 <= bh <= 0.2 * h):
            continue
        region = dark_raw[y:y + bh, x:x + bw]
        if region.mean() < 0.5:
            continue
        solid_rows = (region.mean(axis=1) >= 0.85).mean()
        if solid_rows >= 0.2:
            out[y:y + bh, x:x + bw] = 255 - out[y:y + bh, x:x + bw]
            rects.append((x, y, bw, bh))
    return out, rects


def _find_lines(img: np.ndarray):
    """Long horizontal/vertical rules (table grids, underlines) as thin masks, plus the dark header bands.
    Returns (gray with bands inverted, horizontal mask, vertical mask, band rectangles)."""
    gray, bands = _invert_dark_bands(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    # adaptive threshold also catches faint grey grid lines that a global (Otsu) threshold misses
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 10)
    long_side = max(bw.shape)
    klen = max(60, long_side // 18)          # a rule is far longer than any letter on the page
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen)))
    t = max(5, long_side // 150)             # rules are thin; stems of huge title letters are not
    thick = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (t + 1, t + 1))),
                       np.ones((3, 3), np.uint8))
    horiz[thick > 0] = 0
    vert[thick > 0] = 0
    return gray, horiz, vert, bands


def _remove_table_lines(img: np.ndarray) -> np.ndarray:
    """Erase long horizontal/vertical rules (table grids, underlines). Cell borders touching the text are
    what make Tesseract skip whole table rows; the text itself has no strokes that long."""
    gray, horiz, vert, _ = _find_lines(img)
    mask = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    gray[mask > 0] = 255
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def prepare(img: np.ndarray, rotate: bool | None = None, deskew: bool | None = None):
    """Geometry + clean-up. Returns (image for OCR, horizontal rule mask, vertical rule mask, header bands);
    the masks are in the coordinates of the returned image and are used to rebuild tables."""
    rotate = cfg.AUTO_ROTATE if rotate is None else rotate
    deskew = cfg.AUTO_DESKEW if deskew is None else deskew
    img = _fit_size(img)
    if cfg.FLATTEN_BG:  # must run BEFORE orientation/deskew: shadows fool their binarisation
        img = _flatten_background(img)
    if rotate:
        img = _fix_orientation(img)
    if deskew:
        angle = _estimate_skew(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if angle:
            img = _rotate_bound(img, angle, (255, 255, 255))
    if not (cfg.REMOVE_LINES or cfg.TABLES):
        return img, None, None, []
    gray, horiz, vert, bands = _find_lines(img)
    if cfg.REMOVE_LINES:
        g = gray.copy()
        g[cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8)) > 0] = 255
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img, horiz, vert, bands


def preprocess(img: np.ndarray, rotate: bool | None = None, deskew: bool | None = None) -> np.ndarray:
    return prepare(img, rotate, deskew)[0]
