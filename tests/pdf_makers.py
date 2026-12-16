"""PDF files for tests, written with reportlab (BSD) - no AGPL library is needed to test the service."""
import io

from reportlab.lib.pagesizes import A4
from reportlab.lib import pdfencrypt
from reportlab.pdfgen import canvas


def _canvas(buf, password=None):
    enc = pdfencrypt.StandardEncryption(password, canPrint=1) if password else None
    return canvas.Canvas(buf, pagesize=A4, encrypt=enc)


def text_pdf(pages: list[list[str]], password: str | None = None) -> bytes:
    """One page per list of lines (top to bottom), 12 pt Helvetica."""
    buf = io.BytesIO()
    c = _canvas(buf, password)
    for lines in pages:
        c.setFont("Helvetica", 12)
        for i, t in enumerate(lines):
            c.drawString(72, 842 - 100 - i * 30, t)
        c.showPage()
    c.save()
    return buf.getvalue()


def table_pdf(ruled: bool = True) -> bytes:
    """Invoice sentence, a 4 x 4 table (ruled or not) and a closing sentence."""
    buf = io.BytesIO()
    c = _canvas(buf)
    c.setFont("Helvetica", 12)
    c.drawString(72, 842 - 80, "COMMERCIAL INVOICE No. 2201 - Seller: Prime Electronics Ltd.")
    c.drawString(72, 842 - 100, "Please find the goods listed below.")
    rows = [["Description", "Qty", "Unit price", "Amount"], ["Steel bolts M8", "1200", "0.04", "48.00"],
            ["Brass fittings", "300", "1.20", "360.00"], ["Rubber seals", "5000", "0.02", "100.00"]]
    xs, top, h = [72, 300, 380, 470, 540], 842 - 140, 24
    for r, row in enumerate(rows):
        for x, t in zip(xs, row):
            c.drawString(x + 4, top - r * h - 16, t)
    if ruled:
        c.setLineWidth(0.8)
        for r in range(len(rows) + 1):
            c.line(xs[0], top - r * h, xs[-1], top - r * h)
        for x in xs:
            c.line(x, top, x, top - len(rows) * h)
    c.drawString(72, top - len(rows) * h - 40, "Total: 508.00 USD. Payment within 30 days.")
    c.showPage()
    c.save()
    return buf.getvalue()


def image_pdf(png_bytes: bytes, full_page: bool = False) -> bytes:
    """A scanned page: only a picture, no text layer."""
    from reportlab.lib.utils import ImageReader
    buf = io.BytesIO()
    c = _canvas(buf)
    if full_page:
        c.drawImage(ImageReader(io.BytesIO(png_bytes)), 0, 0, width=595, height=842)
    else:
        c.drawImage(ImageReader(io.BytesIO(png_bytes)), 20, 842 - 40 - 555 * 0.56, width=555, height=555 * 0.56)
    c.showPage()
    c.save()
    return buf.getvalue()


def colour_pdf() -> bytes:
    """A red square on white, to check the channel order of rendered pages."""
    buf = io.BytesIO()
    c = _canvas(buf)
    c.setFillColorRGB(1, 0, 0)
    c.rect(100, 600, 200, 100, fill=1, stroke=0)
    c.showPage()
    c.save()
    return buf.getvalue()
