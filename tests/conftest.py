import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LINES = [
    "COMMERCIAL INVOICE",
    "Invoice No: INV-2026-70418",
    "Seller: Guangzhou Prime Electronics Co., Ltd.",
    "HS 9405.42   200 pcs   2,500.00 USD",
    "Invoice Total: 3,695.00 USD",
]


def make_image(lines=LINES, size=(1500, 700), font_px=40) -> Image.Image:
    im = Image.new("L", size, 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, font_px)
    for i, t in enumerate(lines):
        d.text((60, 60 + i * 100), t, font=f, fill=0)
    return im


def to_bytes(im: Image.Image, fmt="PNG", **kw) -> bytes:
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


@pytest.fixture(scope="session")
def client():
    from warraq.main import app
    return TestClient(app)


@pytest.fixture()
def post(client):
    def _post(name, data, ctype, **form):
        return client.post("/ocr", files={"file": (name, data, ctype)}, data=form)
    return _post


@pytest.fixture(scope="session")
def digital_pdf() -> bytes:
    import pdf_makers
    return pdf_makers.text_pdf([LINES, ["PACKING LIST", "Reference Invoice No: INV-2026-70418", "Total Packages: 9"]])


@pytest.fixture(scope="session")
def scanned_pdf() -> bytes:
    """A PDF whose pages are pictures only (no text layer) -> must go through OCR."""
    import pdf_makers
    return pdf_makers.image_pdf(to_bytes(make_image(size=(1240, 1754), font_px=34)), full_page=True)
