"""Render the editable Markdown manuscript with ReportLab and bundled DejaVu fonts."""
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle, Image, Spacer

HERE = Path(__file__).resolve().parent
PDF = HERE.parent/"output"/"pdf"/"edl.pdf"
W, H = A4
LEFT, WIDTH = 55, W-110
INK, ACCENT, LIGHT = "#152839", "#07655e", "#e9f2f0"
FONT = Path(matplotlib.get_data_path())/"fonts"/"ttf"
for key, file in (("body", "DejaVuSerif"), ("sans", "DejaVuSans"), ("bold", "DejaVuSans-Bold")):
    pdfmetrics.registerFont(TTFont(key, str(FONT/(file+".ttf"))))


def paragraph(s, face="body", size=10.2, leading=14.7, color=INK):
    s = re.sub(r"\[([^]]+)\]\((https://[^)]+)\)",
               r'<link href="\2" color="#07655e"><u>\1</u></link>', escape(s))
    return Paragraph(s, ParagraphStyle("text", fontName=face, fontSize=size, leading=leading,
                                       textColor=colors.HexColor(color)))


def table(lines):
    grid = [[cell.strip() for cell in row.strip("|").split("|")] for row in lines if "---" not in row]
    n = len(grid[0])
    widths = {3: [19, 55, 26], 4: [32, 22, 23, 23], 5: [29, 12, 17, 21, 21],
              6: [23, 14, 14, 16, 17, 16], 7: [21, 10, 12, 13, 15, 14, 15],
              9: [20]+[10]*8}[n]
    rows = [[paragraph(cell, "bold" if not i else "sans", 8.6, 11.1, "#ffffff" if not i else INK)
             for cell in row] for i, row in enumerate(grid)]
    return Table(rows, colWidths=[WIDTH*v/100 for v in widths], style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(LIGHT), colors.white]),
        ("LINEBELOW", (0, -1), (-1, -1), .55, colors.HexColor(ACCENT)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.7), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.7)
    ]))


def elements(block):
    ref = False
    for part in block.strip().split("\n\n"):
        if part.startswith("# "):
            yield paragraph(part[2:], "bold", 23, 28), 0, 10
        elif part.startswith("## "):
            ref = part == "## References"
            yield paragraph(part[3:], "bold", 14, 18, ACCENT), 6, 5
        elif part.startswith("### "):
            yield paragraph(part[4:], "bold", 10.6, 14), 4, 4
        elif part.startswith("|"):
            yield table(part.splitlines()), 2, 5
        elif part.startswith("!["):
            path = HERE/part.split("](")[1][:-1]
            fig = Image(str(path))
            fig.drawHeight = WIDTH*fig.imageHeight/fig.imageWidth
            fig.drawWidth = WIDTH
            yield fig, 3, 5
        elif part.startswith("*"):
            yield paragraph(part.strip("*"), "sans", 8.8, 11.8, "#344d60"), 0, 8
        elif part.startswith("> "):
            for line in part.splitlines():
                eq, number = line[2:].rsplit("(", 1)
                yield Table([[paragraph(eq.strip(), "sans", 11, 15), paragraph("("+number, "sans")]],
                            colWidths=[WIDTH-45, 45], style=TableStyle([
                                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT)),
                                ("LEFTPADDING", (0, 0), (0, -1), 19)])), 0, 2
            yield Spacer(1, 3), 0, 0
        elif ref:
            yield paragraph(part, "sans", 9, 12.3), 0, 6
        else:
            yield paragraph(part), 0, 7


def render():
    manuscript = (HERE/"edl.md").read_text(encoding="utf-8")
    pages = manuscript.split("\n---\n")
    PDF.parent.mkdir(exist_ok=True, parents=True)
    canvas = Canvas(str(PDF), pagesize=A4, invariant=1)
    canvas.setTitle(manuscript.splitlines()[0][2:])
    canvas.setAuthor("Anonymous research draft")
    for page, content in enumerate(pages, 1):
        canvas.setFont("bold", 8)
        canvas.setFillColor(colors.HexColor(ACCENT))
        canvas.drawString(LEFT, H-38, "ECHO-DISCOUNTED LEARNING")
        canvas.setFont("sans", 8)
        canvas.drawRightString(W-LEFT, H-38, "RESEARCH DRAFT    /    JANUARY 2027")
        canvas.setStrokeColor(colors.HexColor("#adc6c2"))
        canvas.line(LEFT, H-46, W-LEFT, H-46)
        canvas.line(LEFT, 45, W-LEFT, 45)
        canvas.drawString(LEFT, 30, "Working manuscript   /   Not peer reviewed")
        canvas.drawRightString(W-LEFT, 30, f"{page}   /   {len(pages)}")
        parts = list(elements(content))
        heights = [obj.wrap(WIDTH, H)[1] for obj, _, _ in parts]
        scale = min(1., (H-117)/sum(h+a+b for h, (_, a, b) in zip(heights, parts)))
        print(page, round(scale, 3), round(sum(heights)))
        if scale < .85:
            raise ValueError(f"Page {page} too long")
        canvas.saveState()
        canvas.translate(LEFT+WIDTH*(1-scale)/2, H-57)
        canvas.scale(scale, scale)
        y = 0
        for (obj, before, after), height in zip(parts, heights):
            y -= before+height
            obj.drawOn(canvas, 0, y)
            y -= after
        canvas.restoreState()
        canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    render()
