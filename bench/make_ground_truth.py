"""Builds a digital 2-page customs-style PDF with KNOWN text (ground truth),
then degraded image variants (resolution, rotation, noise, JPEG)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
import pypdfium2 as pdfium
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))

PAGES = [
 [("DVB",16,"COMMERCIAL INVOICE"),
  ("DV",10,"Invoice No: INV-2026-70418"),
  ("DV",10,"Invoice Date: 14/11/2026"),
  ("DV",10,"Seller: Guangzhou Prime Electronics Co., Ltd."),
  ("DV",10,"Customer: Delta Import & Trade LLC, Cairo, Egypt"),
  ("DV",10,"Country of Origin: China"),
  ("DV",10,"Currency: USD"),
  ("DVB",11,"ITEMS"),
  ("DV",10,"1  LED Panel Lights 60x60  HS 9405.42  200 pcs  12.50  2,500.00"),
  ("DV",10,"2  Lithium-ion Batteries 18650  HS 8507.60  150 pcs  4.80  720.00"),
  ("DV",10,"3  USB-C Charging Cables 1m  HS 8544.42  500 pcs  0.95  475.00"),
  ("DVB",11,"Invoice Total: 3,695.00 USD"),
  ("DV",10,"Declared Value: 3,610.00 USD"),
  ("DV",10,"Payment Terms: 30 days net, FOB Shenzhen"),
 ],
 [("DVB",16,"PACKING LIST"),
  ("DV",10,"Reference Invoice No: INV-2026-70418"),
  ("DV",10,"Shipper: Guangzhou Prime Electronics Co., Ltd."),
  ("DV",10,"Consignee: Delta Import & Trade LLC, Cairo, Egypt"),
  ("DV",10,"Bill of Lading: BL-ALX-559120   Container: MSKU7741209"),
  ("DV",10,"Port of Loading: Shenzhen   Port of Discharge: Alexandria"),
  ("DV",10,"Pkg 1-4  LED Panel Lights  200 pcs  Net 180.0 kg  Gross 196.0 kg"),
  ("DV",10,"Pkg 5-7  Lithium-ion Batteries  150 pcs  Net 95.0 kg  Gross 104.5 kg"),
  ("DV",10,"Pkg 8-9  USB-C Charging Cables  500 pcs  Net 25.0 kg  Gross 28.0 kg"),
  ("DV",10,"Total Packages: 9   Total Gross Weight: 328.5 kg"),
 ],
]
KEY_TOKENS = ["INV-2026-70418","14/11/2026","9405.42","8507.60","8544.42","2,500.00","720.00","475.00",
              "3,695.00","3,610.00","BL-ALX-559120","MSKU7741209","328.5","Guangzhou","Alexandria","Shenzhen"]

def build_pdf(path):
    c = canvas.Canvas(str(path), pagesize=A4); W, H = A4
    for lines in PAGES:
        y = H - 70
        for font, size, text in lines:
            c.setFont(font, size); c.drawString(50, y, text); y -= size + 14
        c.showPage()
    c.save()

pdf = OUT / "gt_digital.pdf"; build_pdf(pdf)
gt = ["\n".join(t for _, _, t in p) for p in PAGES]
(OUT / "gt.json").write_text(json.dumps({"pages": gt, "key_tokens": KEY_TOKENS}, ensure_ascii=False, indent=1))

doc = pdfium.PdfDocument(str(pdf))
def render(page, dpi):
    return np.squeeze(page.render(scale=dpi / 72, grayscale=True).to_numpy())

def rotate(img, ang):
    h, w = img.shape; M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1)
    cos, sin = abs(M[0,0]), abs(M[0,1]); nw, nh = int(h*sin + w*cos), int(h*cos + w*sin)
    M[0,2] += nw/2 - w/2; M[1,2] += nh/2 - h/2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=255)

rng = np.random.default_rng(7)
def noisy(img):
    n = rng.normal(0, 18, img.shape); out = np.clip(img.astype(float) + n, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (3,3), 0.8)

variants = {
 "clean_300":      lambda im: im,
 "lowres_100dpi":  None,   # handled by dpi
 "lowres_72dpi":   None,
 "dpi_150":        None,
 "dpi_200":        None,
 "rot_5deg":       lambda im: rotate(im, 5),
 "rot_-4deg":      lambda im: rotate(im, -4),
 "rot_90":         lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
 "rot_180":        lambda im: cv2.rotate(im, cv2.ROTATE_180),
 "noise_blur":     noisy,
 "jpeg_q25":       "jpeg",
 "scan_combo":     lambda im: noisy(rotate(im, 3)),
}
for name, fn in variants.items():
    for pno in range(len(doc)):
        dpi = 300
        if name == "lowres_100dpi": dpi = 100
        if name == "lowres_72dpi": dpi = 72
        if name == "dpi_150": dpi = 150
        if name == "dpi_200": dpi = 200
        im = render(doc[pno], dpi)
        p = OUT / f"{name}_p{pno+1}"
        if fn == "jpeg":
            cv2.imwrite(str(p) + ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 25])
        else:
            if fn: im = fn(im)
            cv2.imwrite(str(p) + ".png", im)
print("built", len(list(OUT.glob("*.png"))) + len(list(OUT.glob("*.jpg"))), "images")

# ---------------- harder, scan/photo-like variants ----------------
def gradient_shadow(im):
    h, w = im.shape
    x = np.linspace(0.55, 1.0, w)[None, :]; y = np.linspace(0.85, 1.0, h)[:, None]
    return np.clip(im * x * y, 0, 255).astype(np.uint8)

def stamp_and_lines(im):
    out = im.copy(); h, w = out.shape
    for yy in range(int(h*0.12), int(h*0.62), int(h*0.045)):      # ruled table lines
        cv2.line(out, (int(w*0.05), yy), (int(w*0.95), yy), 140, 2)
    overlay = out.copy()
    cv2.putText(overlay, "RECEIVED", (int(w*0.18), int(h*0.55)), cv2.FONT_HERSHEY_SIMPLEX, w/260, 90, max(3, w//300))
    M = cv2.getRotationMatrix2D((w/2, h/2), 25, 1)
    overlay = cv2.warpAffine(overlay, M, (w, h), borderValue=255)
    return cv2.addWeighted(out, 0.55, np.minimum(out, overlay), 0.45, 0)

def perspective(im):
    h, w = im.shape
    src = np.float32([[0,0],[w,0],[w,h],[0,h]]); d = int(w*0.05)
    dst = np.float32([[d,int(h*.02)],[w-int(d*.4),0],[w,h-int(h*.015)],[0,h]])
    return cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=235)

def heavy(im):
    n = rng.normal(0, 38, im.shape); out = np.clip(im.astype(float) + n, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (5,5), 1.3)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 35]); return cv2.imdecode(enc, 0)

HARD = {"hard_shadow": (200, gradient_shadow), "hard_stamp_lines": (200, stamp_and_lines),
        "hard_perspective": (200, perspective), "hard_heavy_noise": (200, heavy),
        "hard_small_text": (110, lambda im: noisy(im)), "hard_combo": (170, lambda im: heavy(perspective(gradient_shadow(rotate(im, 2)))))}
for name, (dpi, fn) in HARD.items():
    for pno in range(len(doc)):
        cv2.imwrite(str(OUT / f"{name}_p{pno+1}.png"), fn(render(doc[pno], dpi)))
print("hard variants added")
