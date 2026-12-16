
import numpy as np
import pytest
from PIL import Image

from conftest import make_image, to_bytes

TOKENS = ["INV-2026-70418", "9405.42", "2,500.00", "3,695.00", "Guangzhou"]


def squash(s: str) -> str:
    return "".join(s.split())


def assert_tokens(text: str, tokens=TOKENS):
    flat = squash(text)
    missing = [t for t in tokens if squash(t) not in flat]
    assert not missing, f"missing tokens: {missing}\n{text}"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_response_is_ocrspace_compatible(post):
    r = post("a.png", to_bytes(make_image()), "image/png")
    assert r.status_code == 200
    j = r.json()
    for key in ("ParsedResults", "OCRExitCode", "IsErroredOnProcessing", "ErrorMessage", "ProcessingTimeInMilliseconds"):
        assert key in j
    assert j["OCRExitCode"] == 1 and j["IsErroredOnProcessing"] is False and j["ErrorMessage"] is None
    assert isinstance(j["ProcessingTimeInMilliseconds"], str)   # OCR.space sends a string
    page = j["ParsedResults"][0]
    assert page["PageNumber"] == 1 and "ParsedText" in page
    assert_tokens(page["ParsedText"])


def test_ignores_ocrspace_form_fields(post):
    """The n8n node keeps sending OCREngine / isTable / ... - they must not break the call."""
    r = post("a.png", to_bytes(make_image()), "image/png",
             OCREngine="3", isTable="true", detectOrientation="true", scale="true", language="eng")
    assert r.json()["OCRExitCode"] == 1


def test_digital_pdf_uses_embedded_text(post, digital_pdf):
    j = post("d.pdf", digital_pdf, "application/pdf").json()
    assert j["OCRExitCode"] == 1
    assert [p["Source"] for p in j["ParsedResults"]] == ["embedded", "embedded"]
    assert_tokens(j["ParsedResults"][0]["ParsedText"])
    assert "Total Packages: 9" in j["ParsedResults"][1]["ParsedText"]


def test_scanned_pdf_goes_through_ocr(post, scanned_pdf):
    j = post("s.pdf", scanned_pdf, "application/pdf").json()
    assert j["OCRExitCode"] == 1
    assert j["ParsedResults"][0]["Source"] == "ocr"
    assert_tokens(j["ParsedResults"][0]["ParsedText"])


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_images_are_fixed(post, angle):
    im = make_image().rotate(angle, expand=True, fillcolor=255)
    j = post("r.png", to_bytes(im), "image/png", engine="tesseract").json()   # isolate: no RapidOCR fallback
    assert_tokens(j["ParsedResults"][0]["ParsedText"])


def test_small_skew_is_fixed(post):
    im = make_image().rotate(4, expand=True, fillcolor=255)
    j = post("k.png", to_bytes(im), "image/png", engine="tesseract").json()
    assert_tokens(j["ParsedResults"][0]["ParsedText"])


def test_uneven_lighting(post):
    arr = np.asarray(make_image(), dtype=float)
    h, w = arr.shape
    shade = np.linspace(0.5, 1.0, w)[None, :] * np.linspace(0.8, 1.0, h)[:, None]
    j = post("l.png", to_bytes(Image.fromarray((arr * shade).astype("uint8"))), "image/png", engine="tesseract").json()
    assert_tokens(j["ParsedResults"][0]["ParsedText"])


def test_jpeg(post):
    j = post("a.jpg", to_bytes(make_image(), "JPEG", quality=40), "image/jpeg").json()
    assert_tokens(j["ParsedResults"][0]["ParsedText"])


def test_multipage_tiff(post):
    pages = [make_image(["INVOICE INV-1001 TOTAL 250.00 USD"], (1400, 300)),
             make_image(["PACKING LIST BL-9007 GROSS 12.5 KG"], (1400, 300))]
    data = to_bytes(pages[0], "TIFF", save_all=True, append_images=pages[1:])
    j = post("m.tif", data, "image/tiff").json()
    assert len(j["ParsedResults"]) == 2
    assert_tokens(j["ParsedResults"][0]["ParsedText"], ["INV-1001", "250.00"])
    assert_tokens(j["ParsedResults"][1]["ParsedText"], ["BL-9007", "12.5"])


def test_blank_page_has_no_text(post):
    j = post("b.png", to_bytes(Image.new("L", (800, 600), 255)), "image/png").json()
    assert j["ParsedResults"][0]["ParsedText"].strip() == ""   # n8n marks this 'failed' (no text)


def test_engines_disagreeing_is_flagged_as_partial(post, monkeypatch):
    """Two engines reading the same page differently means one is wrong: never report a clean success."""
    from warraq import pipeline as eng
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: ("INVOICE TOTAL 100.00", 0.55, [(60, 60, 200, 100)]))
    monkeypatch.setattr(eng, "_run_rapid", lambda img: ("QWERTY ASDFG 999999 ZXCVB", 0.90, [(60, 60, 200, 100)]))
    j = post("a.png", to_bytes(make_image()), "image/png").json()
    assert j["OCRExitCode"] == 2 and "Low OCR confidence" in j["ErrorMessage"][0]


def test_engines_agreeing_keeps_confidence(post, monkeypatch):
    """Low ink coverage alone (logos, photos, barcodes) must NOT cause a false alarm when both engines agree."""
    from warraq import pipeline as eng
    same = ("INVOICE TOTAL 100.00 USD", 0.88, [(60, 60, 200, 100)])
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: same)
    monkeypatch.setattr(eng, "_run_rapid", lambda img: same)
    j = post("a.png", to_bytes(make_image()), "image/png").json()
    assert j["OCRExitCode"] == 1 and j["ParsedResults"][0]["Confidence"] == pytest.approx(0.88)


def test_single_engine_page_with_almost_nothing_read_is_flagged(post, monkeypatch):
    from warraq import pipeline as eng
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: ("INVOICE", 0.95, [(60, 60, 200, 100)]))
    j = post("a.png", to_bytes(make_image()), "image/png", engine="tesseract").json()
    assert j["OCRExitCode"] == 2


# ---- failures must be reported in words the n8n 'Validate' node already understands -------------
def test_not_an_image(post):
    j = post("a.txt", b"hello world", "text/plain").json()
    assert j["OCRExitCode"] == 3 and j["IsErroredOnProcessing"] is True
    assert "Not an image or PDF" in j["ErrorMessage"][0]


def test_corrupted_pdf(post):
    j = post("a.pdf", b"%PDF-1.4 broken", "application/pdf").json()
    assert j["OCRExitCode"] == 3 and "Not an image or PDF" in j["ErrorMessage"][0]


def test_password_protected_pdf(post):
    import pdf_makers
    data = pdf_makers.text_pdf([["secret text " * 10]], password="x")
    j = post("p.pdf", data, "application/pdf").json()
    assert j["OCRExitCode"] == 3 and "password protected" in j["ErrorMessage"][0]


def test_file_too_large(post, monkeypatch):
    from warraq import main
    monkeypatch.setattr(main, "MAX_FILE_MB", 0.001)
    j = post("a.png", to_bytes(make_image()), "image/png").json()
    assert j["OCRExitCode"] == 3 and "too large" in j["ErrorMessage"][0]


def test_missing_file_is_422(client):
    assert client.post("/ocr", data={}).status_code == 422


def test_unknown_language_is_reported(post):
    j = post("a.png", to_bytes(make_image()), "image/png", language="xyz", engine="tesseract").json()
    assert j["OCRExitCode"] == 3 and "not installed" in j["ErrorMessage"][0]


# ---- security -----------------------------------------------------------------------------------
def test_api_key_required_when_configured(client, monkeypatch):
    from warraq import main
    monkeypatch.setattr(main, "API_KEY", "s3cret")
    files = {"file": ("a.png", to_bytes(make_image()), "image/png")}
    assert client.post("/ocr", files=files).status_code == 401
    assert client.post("/ocr", files=files, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/ocr", files=files, headers={"X-API-Key": "s3cret"}).status_code == 200


# ---- unit tests ---------------------------------------------------------------------------------
def test_items_to_text_orders_lines_and_marks_columns():
    from warraq.tables import items_to_text as _items_to_text
    items = [(300, 10, 400, 30, "Total"), (10, 12, 90, 32, "Item"), (500, 11, 600, 31, "9.99"),
             (10, 60, 120, 80, "Next line")]
    out = _items_to_text(items).splitlines()
    assert out[0].startswith("Item") and "\t" in out[0] and out[0].endswith("9.99")
    assert out[1] == "Next line"


def test_ink_coverage_detects_missed_text():
    import cv2
    from warraq.quality import _ink_coverage
    img = cv2.cvtColor(np.asarray(make_image()), cv2.COLOR_GRAY2BGR)
    assert _ink_coverage(img, [(0, 0, img.shape[1], img.shape[0])]) > 0.99
    assert _ink_coverage(img, [(0, 0, img.shape[1], 120)]) < 0.6


@pytest.mark.parametrize("angle", [4, -6, 9])
def test_deskew_estimates_the_skew(angle):
    import cv2
    from warraq.imaging import _estimate_skew, preprocess
    gray = np.asarray(make_image().rotate(angle, expand=True, fillcolor=255))
    est = _estimate_skew(gray)
    assert abs(abs(est) - abs(angle)) <= 0.7 and est * angle < 0      # right size, opposite sign (correction)
    fixed = preprocess(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), rotate=False)
    assert abs(_estimate_skew(cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY))) <= 0.5
