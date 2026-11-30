"""按《软件学报》官网2025年版样例整理 Pandoc Word 稿。

样例来源：官网 /uploadfile/news_images/jos/2026-04-02/软件学报排版样例2025年版.doc。
页面184.15x260mm；正文9pt，英文摘要与参考文献7.5pt。
不复制样例的出版年份、DOI、收稿日期等尚未分配的出版信息。

用法: python3 paper/tools/format_docx_softguide.py <in.docx> [out.docx]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

CN_SONG = "宋体"
CN_HEI = "黑体"
EN_FONT = "Times New Roman"

BODY_PT = 9.0
SMALL_PT = 7.5
H2_PT = 10.5
TITLE_PT = 14.0
LINE_PT = 14.25


def _set_rfonts(rpr, en: str, cn: str) -> None:
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)
    for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rfonts.attrib.pop(qn(f"w:{attribute}"), None)


def set_doc_defaults(doc: Document) -> None:
    styles = doc.styles.element
    dd = styles.find(qn("w:docDefaults"))
    if dd is None:
        return
    rpr = dd.find(qn("w:rPrDefault")).find(qn("w:rPr"))
    if rpr is not None:
        _set_rfonts(rpr, EN_FONT, CN_SONG)


def style_font(style, en: str, cn: str, size_pt: float, bold: bool | None = None) -> None:
    rpr = style.element.get_or_add_rPr()
    _set_rfonts(rpr, en, cn)
    if bold is not None:
        style.font.bold = bold
    style.font.size = Pt(size_pt)
    color = rpr.find(qn("w:color"))
    if color is not None:
        rpr.remove(color)


def exact_line(p, pts: float) -> None:
    pf = p.paragraph_format
    pf.line_spacing = Pt(pts)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY


def first_line_chars(p, chars: int = 2, size_pt: float = BODY_PT) -> None:
    """Word 原生「首行缩进 N 字符」，同时给出 twips 回退值。"""
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars * 100))
    ind.set(qn("w:firstLine"), str(int(size_pt * chars * 20)))


def clear_indent(p) -> None:
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is not None:
        pPr.remove(ind)


def body_paragraph(p, size_pt: float = BODY_PT, indent: bool = True) -> None:
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    exact_line(p, LINE_PT)
    if indent:
        first_line_chars(p, 2, size_pt)
    else:
        clear_indent(p)
    for run in p.runs:
        rpr = run._r.get_or_add_rPr()
        _set_rfonts(rpr, EN_FONT, CN_SONG)
        run.font.size = Pt(size_pt)


def centered_paragraph(p, size_pt: float, bold: bool | None = None, cn: str = CN_SONG) -> None:
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    clear_indent(p)
    for run in p.runs:
        rpr = run._r.get_or_add_rPr()
        _set_rfonts(rpr, EN_FONT, cn)
        run.font.size = Pt(size_pt)
        if bold is not None:
            run.font.bold = bold


def ref_paragraph(p) -> None:
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.left_indent = Pt(2 * SMALL_PT)
    pf.first_line_indent = Pt(-2 * SMALL_PT)
    exact_line(p, 13.0)
    for run in p.runs:
        rpr = run._r.get_or_add_rPr()
        _set_rfonts(rpr, EN_FONT, CN_SONG)
        run.font.size = Pt(SMALL_PT)


def is_standalone_bold(p, text: str) -> bool:
    """整段为粗体的独立短行（如英文题名、算法题名），应居中显示。"""
    if not (0 < len(text) <= 200):
        return False
    runs = [r for r in p.runs if r.text.strip()]
    return bool(runs) and all(r.bold is True for r in runs)


def set_cell_borders(cell, *, top: bool = False, bottom: bool = False,
                     top_sz: int = 12, bottom_sz: int = 12) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        if edge == "top" and top:
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(top_sz))
        elif edge == "bottom" and bottom:
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(bottom_sz))
        else:
            e.set(qn("w:val"), "nil")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        borders.append(e)
    tcPr.append(borders)


def three_line_table(table) -> None:
    table.autofit = False
    width = Cm(15.515) // len(table.columns)
    for column in table.columns:
        column.width = width
    nrows = len(table.rows)
    for r, row in enumerate(table.rows):
        is_first = r == 0
        is_last = r == nrows - 1
        trpr = row._tr.get_or_add_trPr()
        if is_first and trpr.find(qn("w:tblHeader")) is None:
            trpr.append(OxmlElement("w:tblHeader"))
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            cell.width = width
            # 顶线（首行顶）、表头下横线（首行底，细）、底线（末行底，粗）
            set_cell_borders(
                cell,
                top=is_first,
                bottom=is_first or is_last,
                top_sz=12,
                bottom_sz=6 if is_first else 12,
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for p in cell.paragraphs:
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                clear_indent(p)
                exact_line(p, 12.0)
                p.paragraph_format.keep_with_next = nrows <= 4 and not is_last
                for run in p.runs:
                    rpr = run._r.get_or_add_rPr()
                    _set_rfonts(rpr, EN_FONT, CN_SONG)
                    run.font.size = Pt(BODY_PT)
                    if is_first:
                        run.font.bold = True


def format_document(doc: Document) -> None:
    """应用期刊样例版式，保留公式和图片的原始内容。"""
    for section in doc.sections:
        section.page_width = Cm(18.415)
        section.page_height = Cm(26.0)
        section.top_margin = Cm(1.4)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(1.45)
        section.right_margin = Cm(1.45)
        section.header_distance = Cm(1.0)
        section.footer_distance = Cm(1.0)
        section.different_first_page_header_footer = True
        header = section.header.paragraphs[0]
        header.text = "屈占祥：多智能体大语言模型消息门控的时机与收益"
        centered_paragraph(header, SMALL_PT)
        for footer in (section.footer, section.first_page_footer):
            paragraph = footer.paragraphs[0]
            paragraph.clear()
            field = OxmlElement("w:fldSimple")
            field.set(qn("w:instr"), "PAGE")
            paragraph._p.append(field)
            centered_paragraph(paragraph, SMALL_PT)

    set_doc_defaults(doc)

    # 样式级：正文与标题
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if name in [s.name for s in doc.styles]:
            st = doc.styles[name]
            style_font(st, EN_FONT, CN_SONG, BODY_PT)
    if "Heading 1" in [s.name for s in doc.styles]:
        style_font(doc.styles["Heading 1"], EN_FONT, CN_HEI, TITLE_PT, bold=True)
    if "Heading 2" in [s.name for s in doc.styles]:
        style_font(doc.styles["Heading 2"], EN_FONT, CN_HEI, H2_PT, bold=True)
    if "Heading 3" in [s.name for s in doc.styles]:
        style_font(doc.styles["Heading 3"], EN_FONT, CN_HEI, BODY_PT, bold=True)

    # 表题在表前；将旧 Markdown 中表后的独立表题移到其对应表前。
    for p in list(doc.paragraphs):
        previous = p._p.getprevious()
        following = p._p.getnext()
        if (re.match(r"^表\s*\d", p.text)
                and previous is not None and previous.tag == qn("w:tbl")
                and (following is None or following.tag != qn("w:tbl"))):
            previous.addprevious(p._p)

    for p in list(doc.paragraphs):
        text = p.text.strip()
        name = p.style.name
        if not text and (p._p.xpath("./w:pPr/w:pBdr")
                         or p._p.xpath(".//w:pict")):
            p._p.getparent().remove(p._p)
            continue
        if text in {"摘要", "Abstract"} and name == "Heading 2":
            if text == "摘要":
                following = p._p.getnext()
                if following is not None and following.tag == qn("w:p"):
                    from docx.text.paragraph import Paragraph
                    following_paragraph = Paragraph(following, p._parent)
                    following_paragraph.text = "摘  要：" + following_paragraph.text
            p._p.getparent().remove(p._p)
            continue
        if p._p.xpath(".//w:drawing | .//m:oMath | .//m:oMathPara"):
            # 图片与多行公式不可使用固定行高，否则 Word 会裁切内容。
            clear_indent(p)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_together = True
            p.paragraph_format.keep_with_next = bool(p._p.xpath(".//w:drawing"))
        elif name == "Heading 1":
            centered_paragraph(p, TITLE_PT, bold=True, cn=CN_HEI)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(12)
        elif name == "Heading 2":
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.space_before = Pt(8)
            pf.space_after = Pt(4)
            clear_indent(p)
            for run in p.runs:
                rpr = run._r.get_or_add_rPr()
                _set_rfonts(rpr, EN_FONT, CN_HEI)
                run.font.size = Pt(H2_PT)
                run.font.bold = True
        elif name == "Heading 3":
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.space_before = Pt(4)
            pf.space_after = Pt(2)
            clear_indent(p)
            for run in p.runs:
                rpr = run._r.get_or_add_rPr()
                _set_rfonts(rpr, EN_FONT, CN_HEI)
                run.font.size = Pt(BODY_PT)
                run.font.bold = True
        elif name == "Captioned Figure":
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_indent(p)
        elif name == "Image Caption":
            centered_paragraph(p, BODY_PT)
        elif text.startswith("作者："):
            centered_paragraph(p, 12.0)
        elif text.startswith("天翼数字生活") or text.startswith("通讯作者："):
            body_paragraph(p, 8.0, indent=False)
        elif text.startswith("(E-surfing"):
            body_paragraph(p, SMALL_PT, indent=False)
        elif text == "QU Zhanxiang":
            body_paragraph(p, BODY_PT, indent=False)
        elif text.startswith("Message Gating for"):
            body_paragraph(p, 10.5, indent=False)
            p.paragraph_format.keep_with_next = True
        elif text.startswith(("Abstract:", "Key words:")):
            body_paragraph(p, SMALL_PT, indent=False)
            exact_line(p, 11.7)
        elif text.startswith(("摘  要：", "关键词：", "中图分类号")):
            body_paragraph(p, BODY_PT, indent=False)
        elif text[:1] == "表" and any(ch.isdigit() for ch in text[:6]):
            centered_paragraph(p, BODY_PT)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.keep_together = True
        elif is_standalone_bold(p, text):
            centered_paragraph(p, BODY_PT, bold=True, cn=CN_HEI)
        elif len(text) > 2 and text.startswith("[") and text[1].isdigit():
            ref_paragraph(p)
        else:
            body_paragraph(p)

    for table in doc.tables:
        three_line_table(table)

    max_width = Cm(15.515)
    for shape in doc.inline_shapes:
        if shape.width > max_width:
            shape.height = round(shape.height * max_width / shape.width)
            shape.width = max_width

    for name in ("Footnote Text", "footnote text"):
        if name in doc.styles:
            style_font(doc.styles[name], EN_FONT, CN_SONG, SMALL_PT)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法: format_docx_softguide.py <in.docx> [out.docx]")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src
    doc = Document(str(src))
    format_document(doc)
    doc.save(str(dst))
    print(f"saved: {dst}")


if __name__ == "__main__":
    main()
