"""The PDF layer (pypdfium2 + pdfplumber): same answers the OCR pipeline used to get from PyMuPDF."""
import io

import pytest
from PIL import Image

import pdf_makers as M
from warraq import pdf as P


def test_page_count_size_and_text_layer():
    data = M.text_pdf([["PACKING LIST", "Reference Invoice No: INV-2026-70418"], ["Page two has text too, enough."]])
    with P.PdfDocument(data) as doc:
        assert doc.page_count == 2
        page = doc.page(0)
        assert (round(page.width), round(page.height)) == (595, 842)
        assert page.text_length() > 30
        assert page.text().splitlines()[0] == "PACKING LIST"          # reading order, top first


def test_words_have_positions_in_points_top_left_origin():
    with P.PdfDocument(M.text_pdf([["Hello world"]])) as doc:
        w = doc.page(0).words()
    assert [x[4] for x in w] == ["Hello", "world"]
    assert 70 < w[0][0] < 74 and 90 < w[0][1] < 110 and w[0][2] < w[1][0]     # y grows downwards


def test_scanned_page_has_no_text_layer_and_renders():
    png = io.BytesIO(); Image.new("RGB", (600, 330), "white").save(png, "PNG")
    with P.PdfDocument(M.image_pdf(png.getvalue())) as doc:
        page = doc.page(0)
        assert page.text_length() == 0
        img = page.render(100)
    assert img.ndim == 3 and img.shape[2] == 3 and abs(img.shape[1] - 595 * 100 / 72) <= 1


def test_render_is_bgr_with_white_background():
    with P.PdfDocument(M.colour_pdf()) as doc:
        img = doc.page(0).render(72)
    h = img.shape[0]
    b, g, r = img[h - 650, 200]                 # inside the red square (PDF y=650 from the bottom)
    assert (int(b), int(g), int(r)) == (0, 0, 255)
    assert tuple(int(v) for v in img[5, 5]) == (255, 255, 255)


def test_ruled_table_cells():
    with P.PdfDocument(M.table_pdf(ruled=True)) as doc:
        tables = doc.page(0).tables()
    assert len(tables) == 1
    t = tables[0]
    assert tuple(round(v) for v in t.bbox) == (72, 140, 540, 236)
    assert len(t.cells) == 4 and all(len(r) == 4 for r in t.cells)


def test_unruled_table_is_not_reported_by_the_line_finder():
    with P.PdfDocument(M.table_pdf(ruled=False)) as doc:
        assert doc.page(0).tables() == []       # borderless tables are the aligned detector's job


def test_password_and_corrupt_files_raise_clear_errors():
    with pytest.raises(P.PdfPasswordError):
        P.PdfDocument(M.text_pdf([["secret"]], password="pw"))
    with pytest.raises(P.PdfCorruptError):
        P.PdfDocument(b"%PDF-1.4\nthis is not a pdf at all")


def test_arabic_text_layer_is_in_logical_letter_order():
    """pdfminer returns Arabic back to front; the layer must give real words (fixture: synthetic customs page)."""
    import pathlib
    data = (pathlib.Path(__file__).parent / "fixtures" / "arabic_digital.pdf").read_bytes()
    with P.PdfDocument(data) as doc:
        page = doc.page(0)
        text, words = page.text(), {w[4] for w in page.words()}
    for token in ("الحاوية", "المستورد", "ZZZU5611861", "1850.4"):
        assert token in text
    assert {"الحاوية", "النيل", "ZZZU5611861"} <= words
    assert "ةيواحلا" not in text                                   # the reversed spelling
    # whole line in reading order, the container number intact next to the Arabic (PDFium scrambled it: 5611861ZZZU)
    assert "بيان جمركي - المستورد: شركة النيل للتجارة - رقم الحاوية ZZZU5611861 - الوزن 1850.4" in text


def test_visual_line_to_logical_keeps_latin_and_numbers_in_order():
    from warraq.pdf import _logical_token, _visual_line_to_logical as conv
    assert _logical_token("ةيواحلا") == "الحاوية"
    assert _logical_token("Invoice") == "Invoice"
    assert _logical_token(":دروتسملا") == "المستورد:"
    assert conv("1850.4 نزولا") == "الوزن 1850.4"
    assert conv("Invoice No. 123 Total") == "Invoice No. 123 Total"              # left-to-right line: untouched
    # an English sentence with one Arabic word: base direction stays left to right
    assert conv("Importer: Nile ةكرش Co.") == "Importer: Nile شركة Co."


def test_narrow_word_gaps_still_split_into_words():
    """Justified / TeX text can have spaces narrower than 3 pt; they must not glue words together."""
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase.pdfmetrics import stringWidth
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(595, 842))
    x = 72
    for word in ["alpha", "beta", "gamma", "delta"]:
        c.setFont("Helvetica", 12)
        c.drawString(x, 700, word)
        x += stringWidth(word, "Helvetica", 12) + 2.0               # 2 pt gap, 17 % of the font size
    c.showPage(); c.save()
    with P.PdfDocument(buf.getvalue()) as doc:
        assert doc.page(0).text() == "alpha beta gamma delta"
        assert [w[4] for w in doc.page(0).words()] == ["alpha", "beta", "gamma", "delta"]
