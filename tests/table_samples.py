import io
from PIL import Image, ImageDraw, ImageFont
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
def png(im):
    b=io.BytesIO(); im.save(b,"PNG"); return b.getvalue()

def _grid_merged():
    """Grid: merged title cell spanning 2 columns, a 2-line description cell."""
    im=Image.new("L",(1600,900),255); d=ImageDraw.Draw(im); f=ImageFont.truetype(FONT,36)
    xs=[60,640,860,1160,1540]; ys=[60,140,230,360,450,540]
    for y in ys: d.line([xs[0],y,xs[-1],y],fill=0,width=3)
    for x in xs: d.line([x,ys[1],x,ys[-1]],fill=0,width=3)
    d.line([xs[0],ys[0],xs[0],ys[1]],fill=0,width=3); d.line([xs[-1],ys[0],xs[-1],ys[1]],fill=0,width=3)
    d.line([xs[2],ys[0],xs[2],ys[1]],fill=0,width=3)    # title row: cells [0..1] merged, [2..3] merged
    d.text((80,82),"ITEM DETAILS",font=f,fill=0); d.text((880,82),"PRICING",font=f,fill=0)
    hdr=["Description","Qty","Price","Amount"]
    return im,d,f,xs,ys,hdr

def make_grid_merged():
    im,d,f,xs,ys,hdr=_grid_merged()
    # remove the extra vertical line at xs[1] and xs[3] in title row not drawn (only xs[0],xs[2],xs[4]); header row y 140..230
    for x,t in zip(xs,hdr): d.text((x+15,170),t,font=f,fill=0)
    d.text((xs[0]+15,255),"Copper wire 2.5mm",font=f,fill=0); d.text((xs[0]+15,295),"roll of 100 metres",font=f,fill=0)
    for x,t in zip(xs[1:],["4","12.50","50.00"]): d.text((x+15,275),t,font=f,fill=0)
    d.text((xs[0]+15,385),"Switch 10A",font=f,fill=0)
    for x,t in zip(xs[1:],["20","3.00","60.00"]): d.text((x+15,385),t,font=f,fill=0)
    d.text((xs[0]+15,475),"Cable ties",font=f,fill=0)
    for x,t in zip(xs[1:],["500","0.10","50.00"]): d.text((x+15,475),t,font=f,fill=0)
    return png(im)

def make_borderless():
    im=Image.new("L",(1600,700),255); d=ImageDraw.Draw(im); f=ImageFont.truetype(FONT,36)
    d.text((60,40),"PACKING LIST No. PL-2201",font=f,fill=0)
    cols=[60,620,900,1180]; rows=[["Description","Qty","Net kg","Gross kg"],["Steel bolts M8","1200","45.5","48.0"],["Brass fittings","300","12.2","13.1"],["Rubber seals","5000","8.0","9.4"],["Hex nuts M8","2500","30.0","32.2"]]
    for r,row in enumerate(rows):
        for x,t in zip(cols,row): d.text((x,140+r*80),t,font=f,fill=0)
    d.text((60,600),"Goods are packed in 9 cartons.",font=f,fill=0)
    return png(im)

def make_vertical_only():
    im=Image.new("L",(1600,800),255); d=ImageDraw.Draw(im); f=ImageFont.truetype(FONT,36)
    xs=[60,700,900,1200,1540]
    d.line([xs[0],60,xs[-1],60],fill=0,width=3); d.line([xs[0],140,xs[-1],140],fill=0,width=3); d.line([xs[0],720,xs[-1],720],fill=0,width=3)
    for x in xs: d.line([x,60,x,720],fill=0,width=3)
    for x,t in zip(xs,["ITEM","QTY","PRICE","AMOUNT"]): d.text((x+15,85),t,font=f,fill=0)
    rows=[["Widget A","7","12.50","87.50"],["Widget B","30","3.20","96.00"],["Cable 2m","150","0.80","120.00"],["Fuse 5A","40","0.25","10.00"]]
    for r,row in enumerate(rows):
        for x,t in zip(xs,row): d.text((x+15,170+r*80),t,font=f,fill=0)
    return png(im)

def make_horizontal_only():
    im=Image.new("L",(1600,700),255); d=ImageDraw.Draw(im); f=ImageFont.truetype(FONT,36)
    cols=[60,700,950,1250]
    rows=[["ITEM","QTY","PRICE","AMOUNT"],["Widget A","7","12.50","87.50"],["Widget B","30","3.20","96.00"],["Cable 2m","150","0.80","120.00"]]
    for r,row in enumerate(rows):
        y=60+r*100
        d.line([60,y,1540,y],fill=0,width=3)
        for x,t in zip(cols,row): d.text((x+10,y+30),t,font=f,fill=0)
    d.line([60,460,1540,460],fill=0,width=3)
    return png(im)

def make_digital_pdf(ruled=True):
    import pdf_makers
    return pdf_makers.table_pdf(ruled)


def make_borderless_2line():
    im = Image.new("L", (1600, 800), 255); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 36)
    cols = [60, 760, 980, 1260]
    d.text((cols[0], 60), "Description", font=f, fill=0)
    for x, t in zip(cols[1:], ["Qty", "Price", "Amount"]): d.text((x, 60), t, font=f, fill=0)
    d.text((cols[0], 150), "Copper wire 2.5mm", font=f, fill=0); d.text((cols[0], 196), "roll of 100 metres", font=f, fill=0)
    for x, t in zip(cols[1:], ["4", "12.50", "50.00"]): d.text((x, 150), t, font=f, fill=0)
    for y, row in ((330, ["Switch 10A", "20", "3.00", "60.00"]), (420, ["Cable ties", "500", "0.10", "50.00"])):
        for x, t in zip(cols, row): d.text((x, y), t, font=f, fill=0)
    return png(im)


def make_prose():
    im = Image.new("L", (1600, 700), 255); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 34)
    for i, t in enumerate(["This declaration covers the shipment of electronic components from Guangzhou",
                           "to Alexandria port under the terms agreed between the seller and the buyer on 12 March.",
                           "Goods were inspected before loading and found in good condition by the carrier agent.",
                           "Delivery: 15 days. Payment: letter of credit at sight. Insurance: covered by the seller."]):
        d.text((60, 60 + i * 70), t, font=f, fill=0)
    return png(im)


def pdf_of_image(png_bytes: bytes) -> bytes:
    """A scanned PDF: the page is only a picture, no text layer."""
    import pdf_makers
    return pdf_makers.image_pdf(png_bytes)
