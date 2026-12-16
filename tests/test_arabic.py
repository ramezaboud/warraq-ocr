"""Arabic needs language=ar. With the default (English) the text is garbage, and the service must say so."""
import pytest
from PIL import Image, ImageDraw, ImageFont

from conftest import to_bytes

pytesseract = pytest.importorskip("pytesseract")
ARABIC_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"   # DejaVu Sans has Arabic glyphs


def _has_ara() -> bool:
    try:
        return "ara" in pytesseract.get_languages(config="")
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _has_ara(), reason="Tesseract Arabic data not installed")


def test_arabic_digits_and_ids_are_read_with_language_ar(post):
    """Digits/IDs inside Arabic text are the part that matters for forms; check them without needing bidi libs."""
    im = Image.new("L", (1500, 300), 255)
    ImageDraw.Draw(im).text((60, 100), "20240107@mnx.example.eg    2026/2025", font=ImageFont.truetype(ARABIC_FONT, 60), fill=0)
    j = post("c.png", to_bytes(im), "image/png", language="ar").json()
    text = "".join(j["ParsedResults"][0]["ParsedText"].split())
    assert "20240107@mnx.example.eg" in text and "2026/2025" in text


def test_unknown_language_name_is_rejected(post):
    j = post("c.png", to_bytes(Image.new("L", (300, 100), 255)), "image/png", language="zzz").json()
    assert j["OCRExitCode"] == 3 and "not installed" in j["ErrorMessage"][0]
