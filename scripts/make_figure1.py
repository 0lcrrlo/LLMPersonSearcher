"""Figure 1 (system overview) as an editable one-slide PowerPoint, 17 cm wide.

  py -3.12 scripts/make_figure1.py  [--output artifacts/figure1.pptx]

Needs python-pptx.  The example text is the real parser / IRRA-prompt output for a
development-set query (scripts/figure_example.py, person 366); no CCTV image is used.
"""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt
from lxml import etree

FONT = "맑은 고딕"
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0x47, 0x55, 0x69)
BAND = RGBColor(0xF3, 0xF4, 0xF6)
GRAPH = RGBColor(0xEA, 0xF1, 0xFB)
ACCENT = RGBColor(0x1D, 0x4E, 0x89)
NEG = RGBColor(0xC0, 0x39, 0x2B)
UNK = RGBColor(0x9C, 0xA3, 0xAF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def text(shape, lines, size=7.0, color=INK, bold_first=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         italic=False):
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for side in ("margin_left", "margin_right"):
        setattr(frame, side, Cm(0.08))
    frame.margin_top = frame.margin_bottom = Cm(0.04)
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        runs = line if isinstance(line, list) else [(line, {})]
        for content, style in runs:
            run = paragraph.add_run()
            run.text = content
            font = run.font
            font.name = FONT
            font.size = Pt(style.get("size", size if index or not bold_first else size + 0.5))
            font.bold = style.get("bold", bold_first and index == 0)
            font.italic = style.get("italic", italic)
            font.color.rgb = style.get("color", color)
            rpr = run._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):
                element = rpr.find(qn(tag))
                if element is None:
                    element = etree.SubElement(rpr, qn(tag))
                element.set("typeface", FONT)
    return shape


def box(slide, x, y, w, h, lines, fill=WHITE, border=LINE, dash=None, width=0.75, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        **kwargs):
    item = slide.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        item.adjustments[0] = 0.12
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    if border is None:
        item.line.fill.background()
    else:
        item.line.color.rgb = border
        item.line.width = Pt(width)
        if dash:
            item.line.dash_style = dash
    item.shadow.inherit = False
    return text(item, lines, **kwargs)


def label(slide, x, y, w, h, lines, **kwargs):
    item = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    kwargs.setdefault("bold_first", False)
    return text(item, lines, **kwargs)


def path(slide, points, dashed=False, arrow=True, color=LINE):
    """Polyline of straight connectors; arrowhead on the last segment."""

    for index, ((x1, y1), (x2, y2)) in enumerate(zip(points, points[1:])):
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
        line.line.color.rgb = color
        line.line.width = Pt(0.9)
        if dashed:
            line.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if arrow and index == len(points) - 2:
            ln = line.line._get_or_add_ln()
            tail = etree.SubElement(ln, qn("a:tailEnd"))
            tail.set("type", "triangle")
            tail.set("w", "sm")
            tail.set("len", "sm")


def chip(slide, x, y, w, lines, border=ACCENT, dash=None, color=INK, fill=WHITE):
    return box(slide, x, y, w, 0.5, lines, fill=fill, border=border, dash=dash, width=0.9, size=6.5,
               bold_first=False, color=color)


def build(output: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Cm(17.0), Cm(6.6)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # bands
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Cm(17.0), Cm(2.45))
    band.fill.solid()
    band.fill.fore_color.rgb = BAND
    band.line.fill.background()
    band.shadow.inherit = False
    label(slide, 0.2, 0.05, 4.0, 0.4, [[("① 색인 (사전 처리)", {"bold": True, "color": MUTED})]], size=6.5,
          align=PP_ALIGN.LEFT)
    label(slide, 0.2, 2.5, 4.0, 0.4, [[("② 검색 (질의 시)", {"bold": True, "color": MUTED})]], size=6.5,
          align=PP_ALIGN.LEFT)

    # ---------------------------------------------------------------- index
    box(slide, 0.3, 0.75, 2.4, 1.15, ["인물 crop", "YOLO 탐지"])
    box(slide, 3.2, 0.4, 3.1, 0.8, ["VLM 속성 추출", "Qwen2.5-VL, 3회 샘플"])
    box(slide, 3.2, 1.45, 3.1, 0.8, ["IRRA 이미지 인코더", "CUHK-PEDES 학습"])
    box(slide, 10.8, 0.1, 3.0, 1.4, ["속성 DB", "의류·성별·연령대 + c_p"], shape=MSO_SHAPE.FLOWCHART_MAGNETIC_DISK,
        fill=WHITE, anchor=MSO_ANCHOR.BOTTOM)
    box(slide, 6.8, 1.35, 3.3, 0.9, ["임베딩 DB"], shape=MSO_SHAPE.FLOWCHART_MAGNETIC_DISK, fill=WHITE,
        anchor=MSO_ANCHOR.BOTTOM)
    path(slide, [(2.7, 1.1), (2.95, 1.1), (2.95, 0.8), (3.2, 0.8)])
    path(slide, [(2.7, 1.55), (2.95, 1.55), (2.95, 1.85), (3.2, 1.85)])
    path(slide, [(6.3, 0.8), (10.8, 0.8)])
    path(slide, [(6.3, 1.85), (6.8, 1.85)])

    # --------------------------------------------------------------- search
    box(slide, 0.3, 2.95, 2.4, 1.1, ["목격자 질의", "한국어 자연어"])
    label(slide, 0.25, 4.1, 2.55, 2.4,
          ["“40대쯤 여자 같았고, 아마 갈색 코트였던 것 같아요. 검은색 바지 입었고, 가방은 안 멨어요. "
           "신발은 기억 안 나요.”"], size=6.0, color=MUTED, italic=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    box(slide, 3.2, 2.95, 3.1, 1.1, ["질의 해석", "Qwen2.5-7B", "+ 한국어 표지어 규칙"])
    path(slide, [(2.7, 3.5), (3.2, 3.5)])

    # constraint graph panel
    box(slide, 6.8, 2.85, 3.3, 3.55, [""], fill=GRAPH, border=None)
    label(slide, 6.8, 2.88, 3.3, 0.4, [[("제약 그래프", {"bold": True, "size": 7.5})]])
    path(slide, [(6.3, 3.5), (6.8, 3.5)])
    chip(slide, 6.95, 3.35, 1.45, ["코트 · 갈색"], dash=MSO_LINE_DASH_STYLE.DASH)
    chip(slide, 8.5, 3.35, 1.45, ["바지 · 검정"])
    chip(slide, 6.95, 3.95, 1.45, [[("가방 · 없음", {"color": NEG})]], border=NEG)
    chip(slide, 8.5, 3.95, 1.45, [[("신발 · 모름", {"color": MUTED})]], border=UNK,
         dash=MSO_LINE_DASH_STYLE.ROUND_DOT)
    chip(slide, 6.95, 4.55, 1.45, ["여성"], dash=MSO_LINE_DASH_STYLE.DASH)
    chip(slide, 8.5, 4.55, 1.45, ["40~50대"], dash=MSO_LINE_DASH_STYLE.DASH)
    label(slide, 6.85, 5.12, 3.2, 1.25,
          [[("실선 단정 · 점선 추측(c_s↓)", {"color": MUTED})],
           [("빨강 없음 · 회색 모름(제외)", {"color": MUTED})]],
          size=5.5, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)

    # scoring
    box(slide, 10.8, 2.95, 3.0, 1.15,
        ["속성 점수 A(i)", "m = c_p·s + (1−c_p)·π", "Σ c_s·m / Σ c_s"])
    box(slide, 10.8, 4.6, 3.0, 1.35,
        ["IRRA 유사도 E(i)", [("“a middle-aged woman wearing brown coat and black pants”",
                                {"italic": True, "size": 6.0, "color": MUTED})]])
    path(slide, [(12.3, 1.5), (12.3, 2.95)], dashed=True)        # 속성 DB -> A
    path(slide, [(10.1, 3.5), (10.8, 3.5)])                      # graph -> A
    path(slide, [(10.1, 5.25), (10.8, 5.25)])                    # graph -> E (English sentence)
    path(slide, [(10.1, 1.85), (10.45, 1.85), (10.45, 4.85), (10.8, 4.85)], dashed=True)  # 임베딩 DB -> E

    # fusion and ranking
    box(slide, 14.3, 2.95, 2.45, 1.6, ["점수 결합", "S(i) = 0.5·Â(i)", "+ 0.5·Ê(i)", "후보 제외 없음"],
        border=ACCENT, width=1.25)
    box(slide, 14.3, 5.05, 2.45, 0.9, ["후보 순위", "관제 요원 확인"], fill=ACCENT, border=None, color=WHITE)
    path(slide, [(13.8, 3.5), (14.3, 3.5)])
    path(slide, [(13.8, 5.25), (14.05, 5.25), (14.05, 4.2), (14.3, 4.2)])
    path(slide, [(15.525, 4.55), (15.525, 5.05)])

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("artifacts/figure1.pptx"))
    build(parser.parse_args().output)
