"""Arabic/mixed pages: numbers are re-read by a second engine; forms are not tables; RapidOCR has a time budget."""
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import table_samples as S
from warraq import config, rapid, tesseract
from warraq import reconcile as rec


def _w(text, x, y=100, conf=0.9, key=(1, 1, 1)):
    return {"x0": x, "y0": y, "x1": x + 12 * len(text), "y1": y + 24, "text": text, "conf": conf, "key": key}


def _fake_reread(table):
    """Replace the RapidOCR crop reader: returns (text, score) by the Tesseract text found in `table`."""
    def reread(img, box, text, score, force=False, pad_ratio=0.25):
        return table.get(int(box[0][0]), ("", 0.0))
    return reread


def test_wrong_digit_is_replaced_when_the_second_engine_is_clearly_surer(monkeypatch):
    words = [_w("Container", 10), _w("ZZZUS611861", 200, conf=0.62)]
    monkeypatch.setattr(rec, "_rescue_line", _fake_reread({200: ("ZZZU5611861", 0.9)}))
    monkeypatch.setattr(rec, "_add_missed_numbers", lambda img, w: (w, 0))
    out, replaced, unresolved, checked = rec._reconcile_numbers(np.zeros((300, 600, 3), np.uint8), words)
    assert [w["text"] for w in out] == ["Container", "ZZZU5611861"] and replaced == 1 and unresolved == 0


def test_a_confident_tesseract_reading_is_not_overridden_and_emails_are_never_touched(monkeypatch):
    words = [_w("20240107@o9x.example.eg", 10, conf=0.87), _w("4471230", 400, conf=0.95)]
    monkeypatch.setattr(rec, "_rescue_line", _fake_reread({10: ("20240107@o09x.example.eg", 0.88),
                                                           400: ("4471239", 0.8)}))
    monkeypatch.setattr(rec, "_add_missed_numbers", lambda img, w: (w, 0))
    out, replaced, unresolved, _ = rec._reconcile_numbers(np.zeros((300, 600, 3), np.uint8), words)
    assert [w["text"] for w in out] == ["20240107@o9x.example.eg", "4471230"]
    assert replaced == 0 and unresolved == 2          # kept, but the disagreement is counted


def test_agreeing_engines_change_nothing(monkeypatch):
    words = [_w("Invoice", 10), _w("INV-2026-70418", 120)]
    monkeypatch.setattr(rec, "_rescue_line", _fake_reread({120: ("INV-2026-70418", 0.95)}))
    monkeypatch.setattr(rec, "_add_missed_numbers", lambda img, w: (w, 0))
    out, replaced, unresolved, checked = rec._reconcile_numbers(np.zeros((300, 600, 3), np.uint8), words)
    assert (replaced, unresolved, checked) == (0, 0, 1) and out[1]["text"] == "INV-2026-70418"


def test_decimal_point_difference_in_a_plain_number(monkeypatch):
    words = [_w("49,7096", 300, conf=0.88)]
    monkeypatch.setattr(rec, "_rescue_line", _fake_reread({300: ("49.7096", 0.76)}))
    monkeypatch.setattr(rec, "_add_missed_numbers", lambda img, w: (w, 0))
    out, replaced, _, _ = rec._reconcile_numbers(np.zeros((300, 600, 3), np.uint8), words)
    assert out[0]["text"] == "49.7096" and replaced == 1


def test_number_that_tesseract_missed_is_added_to_its_row(monkeypatch):
    words = [_w("الوزن", 500, y=100, key=(3, 1, 1)), _w("12345", 20, y=300, key=(3, 1, 2))]

    class FakeRapid:
        def __call__(self, img, **kw):
            box = [[40, 98], [160, 98], [160, 124], [40, 124]]
            return [(box, "el ss 98765", 0.7), ([[0, 0], [10, 0], [10, 5], [0, 5]], "12345", 0.9)], None

    monkeypatch.setattr(rec, "_get_rapid", lambda: FakeRapid())
    out, added = rec._add_missed_numbers(np.zeros((400, 700, 3), np.uint8), words)
    assert added == 1
    new = out[-1]
    assert new["text"] == "98765" and new["key"] == (3, 1, 1)     # joins the row it sits on; 12345 already present


def test_arabic_page_confidence_drops_when_engines_disagree_on_numbers(monkeypatch):
    im = Image.new("L", (900, 300), 255)
    ImageDraw.Draw(im).text((40, 100), "Invoice 4471230 ref 9920041", font=ImageFont.truetype(S.FONT, 40), fill=0)
    monkeypatch.setattr(rec, "_rescue_line", lambda img, box, t, sc, force=False, pad_ratio=0.25: ("0000000", 0.9))
    monkeypatch.setattr(rec, "_add_missed_numbers", lambda img, w: (w, 0))
    arr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    on = tesseract._run_tesseract(arr, "ar", reconcile=True)[1]
    off = tesseract._run_tesseract(arr, "ar", reconcile=False)[1]
    assert on <= off


def test_forms_drawn_with_boxes_are_not_tables(post):
    """One label or value per box (like a customs declaration or a portal screen) is not a table."""
    im = Image.new("L", (1600, 900), 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(S.FONT, 34)
    for r in range(6):
        y = 60 + r * 120
        d.rectangle([60, y, 1540, y + 120], outline=0, width=3)
        d.line([800, y, 800, y + 120], fill=0, width=3)
        d.text((80, y + 30), ["Customs office", "Importer", "Port", "Vessel", "Arrival", "Reference"][r], font=f, fill=0)
        if r % 3 == 0:
            d.text((820, y + 30), "Alexandria", font=f, fill=0)
    data = S.png(im)
    page = post("form.png", data, "image/png", engine="tesseract").json()["ParsedResults"][0]
    assert page["Tables"] == [] and "Importer" in page["ParsedText"]


def test_rapid_time_budget_is_respected(monkeypatch):
    class FakeRapid:
        def __call__(self, img, **kw):
            box = [[10, 10], [200, 10], [200, 40], [10, 40]]
            return [(box, "weak line", 0.3)] * 30, None

    calls = []
    monkeypatch.setattr(rapid, "_get_rapid", lambda: FakeRapid())
    monkeypatch.setattr(rapid, "_rescue_line", lambda *a, **k: calls.append(1) or ("weak line", 0.3))
    monkeypatch.setattr(config, "RAPID_BUDGET_S", 0.0)
    start = time.time()
    rapid._run_rapid(np.zeros((100, 300, 3), np.uint8))
    assert not calls and time.time() - start < 5
