"""Runs the Python code of an n8n 'Parse OCR Result' node (written for OCR.space responses) against this service's
responses, so an existing n8n workflow keeps working after its HTTP Request node is repointed here."""
from pathlib import Path

from conftest import make_image, to_bytes

NODE_CODE = Path(__file__).parent / "fixtures" / "n8n_parse_ocr_result.txt"


def _node_code() -> str:
    return NODE_CODE.read_text(encoding="utf-8")


def parse_ocr_result(response_json: dict) -> dict:
    scope = {"_items": [{"json": response_json}]}
    code = "def _run():\n" + "\n".join("    " + ln for ln in _node_code().splitlines()) + "\n"
    exec(code, scope)            # noqa: S102 - trusted, repo-local fixture
    return scope["_run"]()[0]["json"]


def test_clean_scan_is_completed(post):
    out = parse_ocr_result(post("a.png", to_bytes(make_image()), "image/png").json())
    assert out["ocr_status"] == "completed"
    assert "INV-2026-70418" in out["extracted_text"] and "--- Page 1 ---" in out["extracted_text"]
    assert out["processing_time_ms"] >= 0 and out["ocr_error"] == ""


def test_fatal_error_is_failed_with_reason(post):
    out = parse_ocr_result(post("a.txt", b"hello", "text/plain").json())
    assert out["ocr_status"] == "failed" and "Not an image or PDF" in out["ocr_error"]


def test_blank_page_is_failed(post):
    from PIL import Image
    out = parse_ocr_result(post("b.png", to_bytes(Image.new("L", (800, 600), 255)), "image/png").json())
    assert out["ocr_status"] == "failed"      # exit code 1 but no text -> the workflow sends it to Human Review


def test_missed_text_is_partial(post, monkeypatch):
    from warraq import pipeline as eng
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: ("INVOICE TOTAL 100.00", 0.55, [(60, 60, 200, 100)]))
    monkeypatch.setattr(eng, "_run_rapid", lambda img: ("QWERTY ASDFG 999999 ZXCVB", 0.90, [(60, 60, 200, 100)]))
    out = parse_ocr_result(post("a.png", to_bytes(make_image()), "image/png").json())
    assert out["ocr_status"] == "partial" and "Low OCR confidence" in out["ocr_error"]


def test_multipage_pdf_keeps_all_pages(post, digital_pdf):
    out = parse_ocr_result(post("d.pdf", digital_pdf, "application/pdf").json())
    assert out["ocr_status"] == "completed"
    assert "--- Page 1 ---" in out["extracted_text"] and "--- Page 2 ---" in out["extracted_text"]
