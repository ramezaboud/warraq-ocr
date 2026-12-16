"""Builds tests/fixtures/arabic_digital.pdf: a synthetic customs summary with a ruled table, a merged-cell table and an
Arabic line that contains a container number and a weight (all values invented).

Needs python-docx and LibreOffice (`soffice`); it is a maintenance script, the tests only read the finished PDF.
    python tests/make_arabic_pdf.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.shared import Pt

OUT = Path(__file__).parent / "fixtures" / "arabic_digital.pdf"


def build(tmp: Path) -> Path:
    d = docx.Document()
    d.styles["Normal"].font.name = "DejaVu Sans"
    d.styles["Normal"].font.size = Pt(11)
    d.add_heading("Customs declaration summary", 1)
    d.add_paragraph("Importer: Nile Trading Co. - Tax ID 123-456-789 - Date 2026-03-14")
    t = d.add_table(rows=1, cols=5)
    t.style = "Table Grid"
    for c, h in zip(t.rows[0].cells, ["Item", "HS code", "Qty", "Net kg", "Value USD"]):
        c.text = h
    for row in [("Steel bolts", "7318.15", "1200", "1850.40", "4,800.00"), ("Brass fittings", "7412.20", "300", "88.40", "360.00"),
                ("Rubber seals", "4016.93", "5000", "120.00", "100.00")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    d.add_paragraph("")
    p = d.add_paragraph("بيان جمركي - المستورد: شركة النيل للتجارة - رقم الحاوية ZZZU5611861 - الوزن 1850.4 كيلو جرام")
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p._p.get_or_add_pPr().append(parse_xml('<w:bidi xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
    d.add_paragraph("")
    m = d.add_table(rows=3, cols=3)
    m.style = "Table Grid"
    m.cell(0, 0).merge(m.cell(0, 2)).text = "Merged title row"
    for i, v in enumerate("ABC"):
        m.cell(1, i).text = v
    for i, v in enumerate(["10", "20", "30"]):
        m.cell(2, i).text = v
    d.add_paragraph("Long text. " * 120)
    path = tmp / "arabic_digital.docx"
    d.save(path)
    return path


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        src = build(Path(tmp))
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(src)], check=True, capture_output=True)
        shutil.copy(Path(tmp) / "arabic_digital.pdf", OUT)
    print("wrote", OUT)
