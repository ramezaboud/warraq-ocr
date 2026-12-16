"""Warraq OCR - self-hosted OCR for scanned and digital documents.

    from warraq import process
    pages = process(open("invoice.pdf", "rb").read(), language="ar")
    print(pages[0].text, pages[0].confidence)

The heavy imports (OpenCV, Tesseract, ONNX) happen on first use, not on `import warraq`.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["process", "OcrError", "PageResult", "__version__"]


def __getattr__(name: str):
    if name == "process":
        from .pipeline import process
        return process
    if name in ("OcrError", "PageResult"):
        from . import models
        return getattr(models, name)
    raise AttributeError(f"module 'warraq' has no attribute {name!r}")
