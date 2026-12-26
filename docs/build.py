# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.9","pypdf>=5,<7"]
# ///
"""Build and validate the Windows release manuals."""

import os
from pathlib import Path
from xml.etree import ElementTree

from manuals import EXTRA, GUIDES, SCREENS
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
OUT.mkdir(exist_ok=True, parents=True)
for font, file in (("Body", "segoeui.ttf"), ("Strong", "segoeuib.ttf")):
    pdfmetrics.registerFont(TTFont(font, str(Path(os.environ["WINDIR"]) / "Fonts" / file)))
version = (
    ElementTree.parse(ROOT / "studio/BardStudio.csproj").findtext(".//Version").rsplit(".", 1)[0]
)
ink = "#132C34"
gray = "#415762"


def build(product, pages, color, tint):
    shots = [product] + [name for name, _ in EXTRA[product]]
    pages = [*pages, SCREENS[product], *[extra for _, extra in EXTRA[product]]]
    target = OUT / f"Bard-{product}-RU.pdf"
    c = Canvas(str(target), pagesize=(595, 842), invariant=True, lang="ru-RU")
    c.setTitle("Bard " + product + " | Руководство пользователя")
    c.setAuthor("Bard Studio")

    def text(x, y, msg, size=12, font="Body", tone=ink, width=505):
        c.setFillColor(HexColor(tone))
        c.setFont(font, size)
        if pdfmetrics.stringWidth(msg, font, size) > width:
            raise ValueError(msg)
        c.drawString(x, 842 - y, msg)

    def paragraph(x, y, msg, w, size, step, tone=gray):
        for line in simpleSplit(msg, "Body", size, w):
            text(x, y, line, size, tone=tone, width=w)
            y += step
        return y

    def rect(x, y, w, h, fill):
        c.setFillColor(HexColor(fill))
        c.rect(x, 842 - y - h, w, h, stroke=0, fill=1)

    for page, (title, intro, steps, tip) in enumerate(pages, 1):
        c.bookmarkPage(str(page))
        c.addOutlineEntry(title, str(page))
        rect(0, 0, 595, 7, color)
        for i, h in enumerate([9, 20, 13, 24, 12]):
            rect(42 + i * 5, 44 - h / 2, 3, h, color)
        text(77, 49, "Bard " + product, 15, "Strong")
        text(383, 48, f"ВЫПУСК {version}     /     WINDOWS X64", 10, "Strong", color, 175)
        text(41, 107, title, 29, "Strong", width=519)
        y = paragraph(43, 139, intro, 506, 13, 19)
        if y > 205:
            raise ValueError(intro)
        y = 207
        if page >= 3:
            from reportlab.lib.utils import ImageReader

            shot = ImageReader(str(ROOT / "docs/screens" / f"{shots[page - 3]}.png"))
            w, h = shot.getSize()
            scale = min(505 / w, 280 / h)
            rect(42, 184, 511, 293, tint)
            c.drawImage(
                shot, (595 - w * scale) / 2, 842 - 330 - h * scale / 2, w * scale, h * scale
            )
            y = 503
        for i, (label, body) in enumerate(steps, 1):
            rect(43, y - 16, 25, 23, tint)
            text(49, y, f"0{i}", 11, "Strong", color)
            text(82, y, label, 15, "Strong", width=465)
            y = paragraph(
                82, y + 24, body, 468, 11.5 if page >= 3 else 12, 16 if page >= 3 else 17
            ) + (15 if page >= 3 else 27)
        if y > 716:
            raise ValueError((product, page, y))
        rect(42, 692, 511, 96, tint)
        rect(42, 692, 4, 96, color)
        text(59, 713, "НА ЗАМЕТКУ", 10, "Strong", color)
        y = paragraph(59, 734, tip, 475, 11.5, 15, ink)
        if y > 794:
            raise ValueError(tip)
        text(42, 818, "BARD    /    РУКОВОДСТВО ПОЛЬЗОВАТЕЛЯ", 9, "Strong", gray)
        text(519, 818, f"{page}  /  {len(pages)}", 10, "Strong", color)
        c.showPage()
    c.save()
    doc = PdfReader(target)
    if len(doc.pages) != len(pages):
        raise ValueError(target)
    for page, (title, _, steps, _) in zip(doc.pages, pages, strict=True):
        content = page.extract_text()
        if len(steps) == 2 and not len(page.images):
            raise ValueError(target)
        if title not in content or any(h not in content for h, _ in steps) or "\ufffd" in content:
            raise ValueError(target)
    print(target)


for product, (color, tint) in {
    "Studio": ("#006E65", "#E1F5EF"),
    "Bridge": ("#3057AF", "#EBF0FF"),
    "Trainer": ("#974224", "#FDEFE5"),
}.items():
    build(product, GUIDES[product], color, tint)
