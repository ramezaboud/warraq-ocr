"""Table reconstruction: cells, merged cells, wrapped cells, borderless tables, digital PDFs, no false positives."""
from pathlib import Path

import table_samples as S

FIXTURES = Path(__file__).parent / "fixtures"


def _page(post, data, name="x.png", ctype="image/png", **form):
    return post(name, data, ctype, **form).json()["ParsedResults"][0]


def _md_rows(text: str) -> list[list[str]]:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in text.splitlines()
            if ln.startswith("|") and not set(ln) <= set("|- ")]
    return rows


def test_sample_invoice_grid_becomes_a_clean_table(post):
    page = _page(post, (FIXTURES / "invoice_table.jpg").read_bytes(), "i.jpg", "image/jpeg")
    grid = next(t for t in page["Tables"] if t["kind"] == "grid")
    rows = grid["rows"]
    assert len(rows) == 5 and all(len(r) == 4 for r in rows)
    assert rows[1] == ["Electrical Panel", "1", "$850.00", "$850.00"]
    assert rows[3][:3] == ["Wiring and Cables", "100", "$0.75"]
    assert "| Installation Service | 5 | $100.00 | $500.00 |" in page["ParsedText"]


def test_letterhead_blocks_are_not_turned_into_a_table(post):
    """The invoice header (sender on the left, invoice data on the right) is text, not a table."""
    page = _page(post, (FIXTURES / "invoice_table.jpg").read_bytes(), "i.jpg", "image/jpeg")
    assert all(t["kind"] == "grid" or "SUBTOTAL" in str(t["rows"]) for t in page["Tables"])
    assert "ELECTRO" in page["ParsedText"].split("|")[0]


def test_merged_header_and_wrapped_cell_in_grid(post):
    page = _page(post, S.make_grid_merged(), engine="tesseract")
    t = page["Tables"][0]
    assert t["kind"] == "grid"
    assert {"row": 0, "col": 0, "rowspan": 1, "colspan": 2} in t["merged"]
    assert {"row": 0, "col": 2, "rowspan": 1, "colspan": 2} in t["merged"]
    assert t["rows"][0][0] == "ITEM DETAILS" and t["rows"][0][2] == "PRICING"
    assert t["rows"][1] == ["Description", "Qty", "Price", "Amount"]
    assert t["rows"][2] == ["Copper wire 2.5mm roll of 100 metres", "4", "12.50", "50.00"]   # 2 lines, ONE cell
    assert len(t["rows"]) == 5


def test_rows_without_horizontal_rules(post):
    t = _page(post, S.make_vertical_only(), engine="tesseract")["Tables"][0]
    assert [r[0] for r in t["rows"]] == ["ITEM", "Widget A", "Widget B", "Cable 2m", "Fuse 5A"]
    assert t["rows"][3] == ["Cable 2m", "150", "0.80", "120.00"]


def test_columns_without_vertical_rules(post):
    t = _page(post, S.make_horizontal_only(), engine="tesseract")["Tables"][0]
    assert t["rows"][2] == ["Widget B", "30", "3.20", "96.00"]


def test_borderless_table_between_paragraphs(post):
    page = _page(post, S.make_borderless(), engine="tesseract")
    t = page["Tables"][0]
    assert t["kind"] == "aligned" and t["rows"][1] == ["Steel bolts M8", "1200", "45.5", "48.0"]
    text = page["ParsedText"]
    assert text.index("PACKING LIST") < text.index("| Description") < text.index("Goods are packed")


def test_borderless_wrapped_cell_stays_one_row(post):
    t = _page(post, S.make_borderless_2line(), engine="tesseract")["Tables"][0]
    assert t["rows"][1] == ["Copper wire 2.5mm roll of 100 metres", "4", "12.50", "50.00"]
    assert len(t["rows"]) == 4


def test_prose_is_never_a_table(post):
    page = _page(post, S.make_prose(), engine="tesseract")
    assert page["Tables"] == [] and "|" not in page["ParsedText"]


def test_plain_page_text_is_unchanged(post):
    page = _page(post, __import__("conftest").to_bytes(__import__("conftest").make_image()), engine="tesseract")
    assert page["Tables"] == [] and "INV-2026-70418" in page["ParsedText"]


def test_digital_pdf_ruled_and_borderless(post):
    for ruled in (True, False):
        page = _page(post, S.make_digital_pdf(ruled), "d.pdf", "application/pdf")
        # ruled: the PDF library finds it; borderless: the aligned detector does. The content must be the same.
        assert page["Source"] == "embedded" and page["Tables"][0]["kind"] == ("pdf" if ruled else "aligned")
        assert page["Tables"][0]["rows"][2] == ["Brass fittings", "300", "1.20", "360.00"]   # decimals intact
        assert "| Rubber seals | 5000 | 0.02 | 100.00 |" in page["ParsedText"]
        text = page["ParsedText"]
        assert text.index("COMMERCIAL INVOICE") < text.index("| Description") < text.index("Total: 508.00")


def test_digital_pdf_without_tables_keeps_its_text(post, digital_pdf):
    page = _page(post, digital_pdf, "d.pdf", "application/pdf")
    assert page["Tables"] == [] and "INV-2026-70418" in page["ParsedText"]


def test_scanned_pdf_table(post):
    page = _page(post, S.pdf_of_image(S.make_grid_merged()), "s.pdf", "application/pdf", engine="tesseract")
    assert page["Source"] == "ocr" and page["Tables"] and page["Tables"][0]["rows"][3][0] == "Switch 10A"


def test_tables_can_be_switched_off(post, monkeypatch):
    from warraq import config as eng
    monkeypatch.setattr(eng, "TABLES", False)
    page = _page(post, S.make_grid_merged(), engine="tesseract")
    assert page["Tables"] == [] and "| " not in page["ParsedText"]


def test_arabic_pages_skip_table_building(post):
    page = _page(post, S.make_grid_merged(), language="ar", engine="tesseract")
    assert page["Tables"] == []
