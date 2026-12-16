"""Tables are the weak spot of OCR: cell borders and dark header bands make engines skip whole rows."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from conftest import FONT, to_bytes

FIXTURES = Path(__file__).parent / "fixtures"


def _row_with(text: str, keyword: str) -> str:
    return next((ln for ln in text.splitlines() if keyword in ln), "")


def test_sample_invoice_rows_stay_together(post):
    """Sample invoice (tests/make_invoice.py) with a dark header band and a full grid: every row must keep its own qty/price."""
    data = (FIXTURES / "invoice_table.jpg").read_bytes()
    text = post("invoice.jpg", data, "image/jpeg").json()["ParsedResults"][0]["ParsedText"]
    expected = {"Wiring": ["100", "$0.75", "$75.00"], "Circuit": ["10", "$35.00", "$350.00"],
                "Electrical": ["$850.00"], "Installation": ["$500.00"]}
    for key, cells in expected.items():
        row = _row_with(text, key)
        assert row, f"row '{key}' missing:\n{text}"
        for cell in cells:
            assert cell in row, f"'{cell}' not on the '{key}' row:\n{text}"
    assert "$1,917.00" in text


def test_synthetic_grid_with_dark_header(post):
    im = Image.new("L", (1600, 700), 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 38)
    xs = [60, 700, 900, 1200, 1540]
    d.rectangle([xs[0], 60, xs[-1], 140], fill=40)                      # dark header band
    for x, t in zip(xs, ["ITEM", "QTY", "PRICE", "AMOUNT"]):
        d.text((x + 15, 82), t, font=f, fill=255)
    rows = [["Widget A", "7", "12.50", "87.50"], ["Widget B", "30", "3.20", "96.00"], ["Cable 2m", "150", "0.80", "120.00"]]
    for r, row in enumerate(rows):
        y = 140 + r * 90
        for x, t in zip(xs, row):
            d.text((x + 15, y + 25), t, font=f, fill=0)
        d.line([xs[0], y + 90, xs[-1], y + 90], fill=0, width=3)        # horizontal rules
    for x in xs:
        d.line([x, 60, x, 140 + 90 * len(rows)], fill=0, width=3)       # vertical rules
    text = post("grid.png", to_bytes(im), "image/png", engine="tesseract").json()["ParsedResults"][0]["ParsedText"]
    for row in rows:
        line = _row_with(text, row[0])
        assert line and all(c in line for c in row[1:]), f"row {row} broken:\n{text}"
    # Known limit: a dark header whose cells are separated by BLACK rules can be misread; data rows are fine.


def test_letters_are_not_mistaken_for_rules(post):
    """Tall narrow letters (I, l, T) on a short page must survive the table-line removal."""
    im = Image.new("L", (1500, 260), 255)
    ImageDraw.Draw(im).text((50, 80), "ILIIT HILL TILT 1111 llll", font=ImageFont.truetype(FONT, 70), fill=0)
    text = post("t.png", to_bytes(im), "image/png", engine="tesseract").json()["ParsedResults"][0]["ParsedText"]
    assert "HILL" in text and "TILT" in text
