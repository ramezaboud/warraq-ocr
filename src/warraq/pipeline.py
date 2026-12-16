"""OCR pipeline.

PDF page with a real text layer  -> text is extracted directly (exact, no OCR)
PDF page without text / image    -> render -> fix orientation -> deskew -> OCR
Engines: Tesseract (first pass, Arabic, keeps word spacing) and RapidOCR (fallback and cross-check in "auto").
"""
from __future__ import annotations

import io
import logging

import numpy as np
from rapidfuzz import fuzz
from PIL import Image, ImageSequence

from . import config as cfg
from .models import OcrError, PageResult
from .imaging import _pil_to_bgr, prepare
from .quality import _ink_coverage, _squash
from .rapid import _run_rapid
from .tesseract import _run_tesseract
from . import pdf as pdflib
from . import tables, validators

log = logging.getLogger(__name__)


def _ocr_image(img: np.ndarray, language: str, engine: str,
               preprocess_opts: dict | None = None) -> tuple[str, float, str, list[dict]]:
    """engine = "tesseract" | "rapidocr" | "auto".

    auto: Tesseract first (fast, keeps word spacing, Arabic). If it is unsure (low confidence, almost no
    text, or little of the page's ink was recognised) RapidOCR reads the page too:
      * the clearly more confident result wins (Tesseract keeps ties, it preserves word spacing);
      * if the two engines DISAGREE the confidence is scaled down by their agreement, because
        two engines reading the same page differently means at least one of them is wrong.
    Single-engine pages (Arabic, explicit engine) are only flagged when almost nothing was recognised.
    """
    img, hmask, vmask, bands = prepare(img, **(preprocess_opts or {}))
    arabic = any(p in language.lower() for p in ("ar", "ara"))
    cross_check = engine == "auto" and not arabic
    if engine == "rapidocr":
        text, conf, boxes = _run_rapid(img)
        chosen = "rapidocr"
    else:
        text, conf, boxes = _run_tesseract(img, language, reconcile=engine == "auto")
        chosen = "tesseract"
    coverage = _ink_coverage(img, boxes)
    agree = 1.0
    if cross_check and (conf < cfg.AUTO_FALLBACK_CONF or len(text.strip()) < 20 or coverage < cfg.COVERAGE_OK):
        try:
            r_text, r_conf, r_boxes = _run_rapid(img)
            agree = fuzz.ratio(_squash(text), _squash(r_text)) / 100
            if r_conf > conf + 0.05:
                text, conf, chosen, boxes = r_text, r_conf, "rapidocr", r_boxes
        except Exception:  # noqa: BLE001 - keep the Tesseract result if the 2nd engine fails
            log.exception("RapidOCR cross-check failed")
    elif coverage < cfg.COVERAGE_FLOOR:
        conf *= coverage
    if agree < cfg.AGREE_OK:
        conf *= agree
    log.debug("coverage=%.2f agreement=%.2f conf=%.2f engine=%s", coverage, agree, conf, chosen)
    found: list[dict] = []
    # Tables: only for left-to-right scripts (Arabic tables read right-to-left; not supported) and only when the
    # engine returned words with their text (always true for real runs).
    if cfg.TABLES and not arabic and hmask is not None and boxes and len(boxes[0]) == 5:
        try:
            rebuilt = tables.reconstruct(boxes, hmask, vmask, bands)
            if rebuilt:
                text, found = rebuilt[0], [t.as_dict() for t in rebuilt[1]]
        except Exception:  # noqa: BLE001 - table rebuilding must never lose the plain OCR text
            log.exception("table reconstruction failed")
    return text, conf, chosen, found


# --------------------------------------------------------------------------
# File handling
# --------------------------------------------------------------------------
def _validate(page: PageResult) -> PageResult:
    """Run the enabled field validators (see warraq.validators). OCR text may be corrected by a validator that is
    certain; text-layer PDF text is never changed (it is what the document says), only checked."""
    if cfg.VALIDATORS and page.text and not page.error:
        try:
            page.text, page.checks = validators.run(page.text, may_correct=page.source != "embedded")
            if any(c.get("status") == "invalid" for c in page.checks):
                page.confidence *= 0.8       # a key field that fails its own check: a human must look
        except Exception:  # noqa: BLE001 - validation must never lose the OCR text
            log.exception("field validation failed")
    return page


def _page_from_pdf(page: "pdflib.PdfPage", number: int, language: str, engine: str) -> PageResult:
    if page.text_length() >= cfg.EMBEDDED_MIN_CHARS:          # cheap check first: scanned pages skip the layout analysis
        try:
            embedded = page.text()
        except Exception:  # noqa: BLE001 - a text layer we cannot parse: fall back to OCR
            log.exception("text layer of page %s unreadable", number)
            embedded = ""
        if len(embedded) >= cfg.EMBEDDED_MIN_CHARS:
            text, found = embedded, []
            if cfg.TABLES:
                try:
                    rebuilt = tables.from_pdf_page(page)
                    if rebuilt:
                        text, found = rebuilt[0], [t.as_dict() for t in rebuilt[1]]
                except Exception:  # noqa: BLE001 - keep the plain text layer
                    log.exception("pdf table extraction failed")
            return _validate(PageResult(number, text, 1.0, "embedded", "pdf-text", tables=found))
    dpi = min(cfg.RENDER_DPI, cfg.MAX_SIDE / (max(page.width, page.height) / 72))
    text, conf, used, found = _ocr_image(page.render(dpi), language, engine)
    return _validate(PageResult(number, text, conf, "ocr", used, tables=found))


def process(data: bytes, language: str = "en", engine: str = "auto") -> list[PageResult]:
    """Return one PageResult per page. Raises OcrError for whole-file problems."""
    if not data:
        raise OcrError("Empty file")
    pages: list[PageResult] = []

    if data[:5] == b"%PDF-":
        try:
            doc = pdflib.PdfDocument(data)
        except pdflib.PdfPasswordError as exc:
            raise OcrError("PDF is password protected") from exc
        except pdflib.PdfCorruptError as exc:
            raise OcrError(f"Not an image or PDF (corrupted PDF: {exc})") from exc
        total = doc.page_count
        try:
            for idx in range(min(total, cfg.MAX_PAGES)):
                try:
                    pages.append(_page_from_pdf(doc.page(idx), idx + 1, language, engine))
                except OcrError:
                    raise
                except Exception as exc:
                    log.exception("page %s failed", idx + 1)
                    pages.append(PageResult(idx + 1, error=f"Page {idx + 1} failed: {type(exc).__name__}"))
        finally:
            doc.close()
        if total > cfg.MAX_PAGES:
            pages.append(PageResult(cfg.MAX_PAGES + 1, error=f"Only the first {cfg.MAX_PAGES} of {total} pages were processed"))
        return pages

    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except Exception as exc:
        raise OcrError("Not an image or PDF (unsupported or corrupted file)") from exc
    for idx, frame in enumerate(ImageSequence.Iterator(pil)):
        if idx >= cfg.MAX_PAGES:
            pages.append(PageResult(idx + 1, error=f"Only the first {cfg.MAX_PAGES} frames were processed"))
            break
        try:
            text, conf, used, found = _ocr_image(_pil_to_bgr(frame.copy()), language, engine)
            pages.append(_validate(PageResult(idx + 1, text, conf, "ocr", used, tables=found)))
        except OcrError:
            raise
        except Exception as exc:
            log.exception("frame %s failed", idx + 1)
            pages.append(PageResult(idx + 1, error=f"Page {idx + 1} failed: {type(exc).__name__}"))
    return pages
