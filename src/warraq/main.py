"""HTTP layer. Response mimics OCR.space so the existing 'Parse OCR Result' node keeps working."""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

from . import __version__
from . import config as cfg
from . import models
from . import pipeline as eng

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("warraq")

API_KEY = os.getenv("OCR_API_KEY", "")
MAX_FILE_MB = float(os.getenv("OCR_MAX_FILE_MB", "25"))
_slots = threading.BoundedSemaphore(int(os.getenv("OCR_MAX_CONCURRENT", "2")))

app = FastAPI(title="Warraq OCR", version=__version__)
if not API_KEY:
    log.warning("OCR_API_KEY is not set - the service accepts unauthenticated requests. Set it in production.")


def _result(pages: list[models.PageResult], started: float, fatal: str | None = None) -> dict:
    elapsed = str(int((time.time() - started) * 1000))
    if fatal:
        return {"ParsedResults": [], "OCRExitCode": 3, "IsErroredOnProcessing": True,
                "ErrorMessage": [fatal], "ErrorDetails": fatal, "ProcessingTimeInMilliseconds": elapsed}
    messages, parsed = [], []
    for p in pages:
        parsed.append({
            "PageNumber": p.number,
            "FileParseExitCode": -10 if p.error else 1,
            "ParsedText": p.text,
            "Confidence": round(p.confidence, 3),
            "Source": p.source,
            "Engine": p.engine,
            "Tables": p.tables,
            "Checks": p.checks,
            "ErrorMessage": p.error,
        })
        if p.error:
            messages.append(p.error)
        elif p.text and p.confidence < cfg.LOW_CONFIDENCE:
            messages.append(f"Low OCR confidence on page {p.number} ({p.confidence:.2f})")
    ok_pages = [p for p in pages if not p.error]
    if not ok_pages:
        code, errored = 3, True
    elif messages:
        code, errored = 2, False  # partial: some pages failed or are low confidence
    else:
        code, errored = 1, False
    return {"ParsedResults": parsed, "OCRExitCode": code, "IsErroredOnProcessing": errored,
            "ErrorMessage": messages or None, "ErrorDetails": None, "ProcessingTimeInMilliseconds": elapsed}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ocr")
def ocr(
    file: UploadFile = File(...),
    language: str = Form("en"),
    engine: str = Form("auto"),
    x_api_key: str | None = Header(default=None),
) -> dict:
    if API_KEY and not (x_api_key and hmac.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    started = time.time()
    limit = int(MAX_FILE_MB * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        return _result([], started, fatal=f"File too large (limit {MAX_FILE_MB:g} MB)")
    if not _slots.acquire(timeout=60):
        raise HTTPException(status_code=503, detail="OCR service busy, retry shortly")
    try:
        pages = eng.process(data, language=language, engine=engine)
        result = _result(pages, started)
    except models.OcrError as exc:
        result = _result([], started, fatal=str(exc))
    except Exception:
        log.exception("unexpected OCR failure")
        result = _result([], started, fatal="Internal OCR error")
    finally:
        _slots.release()
    log.info("ocr done bytes=%d pages=%d code=%s ms=%s", len(data), len(result["ParsedResults"]),
             result["OCRExitCode"], result["ProcessingTimeInMilliseconds"])
    return result
