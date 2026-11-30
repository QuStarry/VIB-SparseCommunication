"""投稿版式的结构回归，不依赖桌面 Word 或模型请求。"""
import importlib.util
from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def formatter():
    path = Path(__file__).resolve().parents[1] / "paper/tools/format_docx_softguide.py"
    spec = importlib.util.spec_from_file_location("paper_docx_format", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_page_matches_official_sample():
    doc = Document()
    formatter().format_document(doc)
    section = doc.sections[0]
    assert abs(section.page_width.cm - 18.415) < 0.01
    assert abs(section.page_height.cm - 26) < 0.01
    assert abs(section.left_margin.cm - 1.45) < 0.01


def test_equation_is_not_clipped_by_exact_line_height():
    doc = Document()
    paragraph = doc.add_paragraph()
    paragraph._p.append(OxmlElement("m:oMath"))
    formatter().format_document(doc)
    assert paragraph.paragraph_format.line_spacing_rule != WD_LINE_SPACING.EXACTLY
    assert paragraph._p.xpath(".//m:oMath")


def test_table_header_repeats_and_caption_precedes_table():
    doc = Document()
    table = doc.add_table(rows=2, cols=5)
    caption = doc.add_paragraph("表 1 测试结果")
    formatter().format_document(doc)
    assert caption._p.getnext() is table._tbl
    assert table.rows[0]._tr.xpath("./w:trPr/w:tblHeader")
    assert all(row._tr.xpath("./w:trPr/w:cantSplit") for row in table.rows)


def test_english_abstract_and_reference_font_sizes():
    doc = Document()
    abstract = doc.add_paragraph("Abstract: Test.")
    reference = doc.add_paragraph("[1] Example reference.")
    formatter().format_document(doc)
    assert abstract.runs[0].font.size.pt == 7.5
    assert reference.runs[0].font.size.pt == 7.5


def test_reference_uses_sample_line_spacing():
    doc = Document()
    reference = doc.add_paragraph("[1] Example reference.")
    formatter().format_document(doc)
    assert reference.paragraph_format.line_spacing.pt == 13.0


def test_caption_between_tables_stays_before_its_table():
    doc = Document()
    first = doc.add_table(rows=2, cols=2)
    caption = doc.add_paragraph("表 1(b) 第二部分")
    second = doc.add_table(rows=2, cols=2)
    formatter().format_document(doc)
    assert caption._p.getprevious() is first._tbl
    assert caption._p.getnext() is second._tbl


def test_page_number_is_a_field():
    doc = Document()
    formatter().format_document(doc)
    field = doc.sections[0].footer.paragraphs[0]._p.find(qn("w:fldSimple"))
    assert field.get(qn("w:instr")) == "PAGE"
