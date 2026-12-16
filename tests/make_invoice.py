"""Draws the sample invoice used by the table tests (own artwork, so the repository carries no third-party image).

    python tests/make_invoice.py            # rewrites tests/fixtures/invoice_table.jpg
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAVY, INK = (22, 38, 74), (40, 40, 40)
OUT = Path(__file__).parent / "fixtures" / "invoice_table.jpg"


def make_invoice() -> Image.Image:
    W, H = 800, 1200
    im = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(im)
    f = lambda size, bold=False: ImageFont.truetype(BOLD if bold else FONT, size)   # noqa: E731

    d.text((50, 70), "INVOICE", font=f(56, True), fill=NAVY)
    d.text((470, 150), "ELECTRO", font=f(54, True), fill=NAVY)
    for i, t in enumerate(["4567 Industrial Rd, Suite", "100, Metropolis, NY 01234", "(555) 987-6543"]):
        d.text((500 + 40 * (i == 2), 238 + 32 * i), t, font=f(21), fill=INK)

    for i, (k, v) in enumerate([("Invoice #12345", ""), ("Invoice date", "04/15/2024"), ("Due date", "04/30/2024")]):
        d.text((50, 274 + 38 * i), k, font=f(21), fill=INK)
        d.text((210, 274 + 38 * i), v, font=f(21), fill=INK)
    for i, (k, v) in enumerate([("Invoice #", "12745"), ("Invoice date", "04/15/2024"), ("Due date", "04/30/2024")]):
        d.text((490, 345 + 38 * i), k, font=f(21), fill=INK)
        d.text((640, 345 + 38 * i), v, font=f(21), fill=INK)

    d.text((50, 430), "BILL TO", font=f(22, True), fill=NAVY)
    d.text((50, 470), "John Doe", font=f(22, True), fill=INK)
    d.text((50, 508), "123 Elm St,", font=f(21), fill=INK)
    d.text((50, 540), "Business City, NY 10001", font=f(21), fill=INK)

    xs, top, row_h = [40, 320, 440, 590, 760], 590, 56
    d.rectangle([xs[0], top, xs[-1], top + row_h], fill=NAVY)
    for x0, x1, t in zip(xs, xs[1:], ["DESCRIPTION", "QTY", "UNIT PRICE", "AMOUNT"]):
        w = d.textlength(t, font=f(19, True))
        d.text((x0 + 18 if t == "DESCRIPTION" else (x0 + x1) / 2 - w / 2, top + 17), t, font=f(19, True), fill="white")
    rows = [["Electrical Panel", "1", "$850.00", "$850.00"], ["Circuit Breakers", "10", "$35.00", "$350.00"],
            ["Wiring and Cables", "100", "$0.75", "$75.00"], ["Installation Service", "5", "$100.00", "$500.00"]]
    for r, row in enumerate(rows):
        y = top + row_h * (r + 1)
        for c, (x0, x1, t) in enumerate(zip(xs, xs[1:], row)):
            w = d.textlength(t, font=f(21))
            d.text((x0 + 18 if c == 0 else (x0 + x1) / 2 - w / 2, y + 16), t, font=f(21), fill=INK)
    bottom = top + row_h * (len(rows) + 1)
    for r in range(2, len(rows) + 2):
        d.line([xs[0], top + row_h * r, xs[-1], top + row_h * r], fill=(140, 140, 140), width=2)
    for x in xs:
        d.line([x, top + row_h, x, bottom], fill=(140, 140, 140), width=2)       # the header band stays one solid block

    for i, (k, v) in enumerate([("SUBTOTAL", "$1,775.00"), ("TAX (8.0%)", "142.00")]):
        d.text((440, bottom + 24 + 36 * i), k, font=f(20, True), fill=INK)
        d.text((760 - d.textlength(v, font=f(20)), bottom + 24 + 36 * i), v, font=f(20), fill=INK)
    d.line([440, bottom + 100, 760, bottom + 100], fill=(140, 140, 140), width=2)
    d.text((440, bottom + 112), "TOTAL", font=f(21, True), fill=INK)
    d.text((760 - d.textlength("$1,917.00", font=f(21, True)), bottom + 112), "$1,917.00", font=f(21, True), fill=INK)
    d.text((140, bottom + 210), "THANK YOU FOR YOUR BUSINESS!", font=f(22, True), fill=NAVY)
    return im


if __name__ == "__main__":
    make_invoice().save(OUT, quality=92)
    print("wrote", OUT)
