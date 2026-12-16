"""PDF access in one place, with permissively licensed libraries only.

  pypdfium2  (BSD / Apache-2.0)  open the file, detect passwords, render pages to images, detect a text layer
  pdfplumber (MIT)               text and words with positions, ruled tables (digital PDFs)

Right-to-left text (Arabic, Hebrew): PDF producers draw glyphs in VISUAL order, so a text extractor returns Arabic
words with their letters back to front. They are put back in logical order here (`_visual_line_to_logical`), from
glyph positions only. PDFium's own bidi reordering was not used: it changes between versions and scrambles
Latin words next to Arabic (a container number came out as `5611861ZZZU`).

The rest of the service only talks to this module, so the PDF library can be replaced without touching the
OCR pipeline. Coordinates are PDF points, origin top-left (the same convention as the scan code uses for pixels).
"""
from __future__ import annotations

import io
import re
import threading
import unicodedata
from dataclasses import dataclass

import numpy as np
import pdfplumber
import pypdfium2 as pdfium

# PDFium is not thread-safe; the HTTP server runs requests in a thread pool.
_PDFIUM = threading.RLock()

_RTL = re.compile("[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]")   # Hebrew, Arabic and their presentation forms
_SPACE_RATIO = 0.15      # pdfplumber: a gap wider than 15 % of the font size is a space (TeX/justified text has narrow spaces)


def _is_rtl_token(tok: str) -> bool:
    return bool(_RTL.search(tok))


def _is_ltr_token(tok: str) -> bool:
    return not _is_rtl_token(tok) and any(c.isalnum() for c in tok)


def _logical_token(tok: str) -> str:
    """One word read left to right on the page -> its letters in reading order (digits and Latin runs stay as printed)."""
    if not _is_rtl_token(tok):
        return tok
    tok = unicodedata.normalize("NFKC", tok)              # presentation forms / lam-alef ligatures -> base letters
    runs = re.findall(r"[0-9A-Za-z]+(?:[.,:/\-][0-9A-Za-z]+)*|[^0-9A-Za-z]+", tok)
    out = [r if re.match(r"[0-9A-Za-z]", r) else r[::-1] for r in runs]
    return "".join(reversed(out))


def _visual_line_to_logical(line: str) -> str:
    """A text line as drawn on the page (left to right) -> reading order, the way the Unicode bidi algorithm would
    show it: right-to-left words and runs are reversed, Latin/number runs keep their own order."""
    tokens = line.split(" ")
    kinds = ["R" if _is_rtl_token(t) else "L" if _is_ltr_token(t) else "N" for t in tokens]
    r_letters = sum(1 for t in tokens for c in t if _RTL.match(c))
    l_letters = sum(1 for t in tokens for c in t if c.isascii() and c.isalpha())
    base = "R" if r_letters >= l_letters else "L"
    for i, k in enumerate(kinds):                         # neutrals (-, :, empty) follow their neighbours, else the base
        if k == "N":
            left = next((kinds[j] for j in range(i - 1, -1, -1) if kinds[j] != "N"), base)
            right = next((kinds[j] for j in range(i + 1, len(kinds)) if kinds[j] != "N"), base)
            kinds[i] = left if left == right else base
    runs: list[tuple[str, list[str]]] = []
    for tok, k in zip(tokens, kinds):
        if runs and runs[-1][0] == k:
            runs[-1][1].append(tok)
        else:
            runs.append((k, [tok]))
    ordered = reversed(runs) if base == "R" else runs
    words: list[str] = []
    for k, toks in ordered:
        words.extend([_logical_token(t) for t in reversed(toks)] if k == "R" else toks)
    return " ".join(words)


class PdfPasswordError(Exception):
    """The PDF needs a password."""


class PdfCorruptError(Exception):
    """The file is not a readable PDF."""


@dataclass
class PdfTable:
    bbox: tuple[float, float, float, float]
    cells: list[list[tuple[float, float, float, float] | None]]   # rows of cell boxes; None = covered by a merged cell


class PdfDocument:
    def __init__(self, data: bytes):
        self._data = data
        self._plumber: pdfplumber.PDF | None = None
        with _PDFIUM:
            try:
                self._doc = pdfium.PdfDocument(data)
            except pdfium.PdfiumError as exc:
                if "password" in str(exc).lower():
                    raise PdfPasswordError("PDF is password protected") from exc
                raise PdfCorruptError(str(exc)) from exc
            except Exception as exc:  # noqa: BLE001
                raise PdfCorruptError(str(exc)) from exc
            self.page_count = len(self._doc)

    def page(self, index: int) -> "PdfPage":
        return PdfPage(self, index)

    def _plumber_page(self, index: int):
        if self._plumber is None:
            try:
                self._plumber = pdfplumber.open(io.BytesIO(self._data))
            except Exception as exc:  # noqa: BLE001 - e.g. a PDF pdfminer cannot parse
                raise PdfCorruptError(str(exc)) from exc
        return self._plumber.pages[index]

    def close(self) -> None:
        if self._plumber is not None:
            self._plumber.close()
        with _PDFIUM:
            self._doc.close()

    def __enter__(self) -> "PdfDocument":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PdfPage:
    def __init__(self, doc: PdfDocument, index: int):
        self._doc, self._index = doc, index
        with _PDFIUM:
            self.width, self.height = doc._doc[index].get_size()

    def text_length(self) -> int:
        """Characters in the text layer (cheap: no layout analysis). 0 for a scanned page."""
        with _PDFIUM:
            page = self._doc._doc[self._index]
            try:
                return len(page.get_textpage().get_text_range().strip())
            except Exception:  # noqa: BLE001
                return 0

    def text(self) -> str:
        """Text layer in reading order (columns and lines by position; right-to-left lines in logical order)."""
        page = self._doc._plumber_page(self._index)
        try:
            text = (page.extract_text(x_tolerance_ratio=_SPACE_RATIO) or "").strip()
        finally:
            page.flush_cache()
        if _RTL.search(text):
            text = "\n".join(_visual_line_to_logical(line) if _RTL.search(line) else line for line in text.split("\n"))
        return text

    def words(self) -> list[tuple[float, float, float, float, str]]:
        """(x0, top, x1, bottom, text) for every word; right-to-left words have their letters in logical order."""
        page = self._doc._plumber_page(self._index)
        try:
            return [(w["x0"], w["top"], w["x1"], w["bottom"], _logical_token(w["text"]))
                    for w in page.extract_words(x_tolerance_ratio=_SPACE_RATIO)]
        finally:
            page.flush_cache()

    def tables(self) -> list[PdfTable]:
        """Tables drawn with ruling lines / rectangles."""
        page = self._doc._plumber_page(self._index)
        try:
            return [PdfTable(tuple(t.bbox), [list(r.cells) for r in t.rows]) for t in page.find_tables()]
        finally:
            page.flush_cache()

    def render(self, dpi: float) -> np.ndarray:
        """The page as a BGR image (white background)."""
        with _PDFIUM:
            bitmap = self._doc._doc[self._index].render(scale=dpi / 72)
            arr = bitmap.to_numpy()
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return np.ascontiguousarray(arr[:, :, :3])
