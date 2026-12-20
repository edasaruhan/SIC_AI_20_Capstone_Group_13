#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "HeatShield_Turkiye_Data_Preparation_Feature_Engineering.md"
OUTPUT = ROOT / "deliverables" / "HeatShield_Turkiye_Data_Preparation_Feature_Engineering.docx"
FIGURES = ROOT / "outputs" / "data_preparation" / "figures"

FIGURES_AFTER_SECTION = {
    "Data Cleaning and Quality Assurance": [
        ("01_qa_coverage.png", "Figure 1. Sequential retention of urban cells after Landsat QA and final model-readiness checks."),
    ],
    "Exploratory Data Analysis": [
        ("02_lst_distribution.png", "Figure 2. Distribution of the 2021–2025 median summer land surface temperature by city."),
        ("04_ndvi_lst_relationship.png", "Figure 3. Cell-level relationship between median NDVI and median summer LST."),
        ("05_land_cover_profile.png", "Figure 4. Mean Dynamic World land-cover probabilities for the model-ready cells."),
        ("03_feature_correlations.png", "Figure 5. Pooled Pearson correlation matrix for the LST target and physical predictors."),
    ],
}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=70, start=90, bottom=70, end=90) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_inline_markup(paragraph, text: str) -> None:
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Courier New"
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(part)


def add_table(document: Document, rows: list[list[str]]) -> None:
    header, *body = rows
    table = document.add_table(rows=1, cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    for index, value in enumerate(header):
        cell = table.rows[0].cells[index]
        cell.text = value
        set_cell_shading(cell, "355C7D")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.bold = True
            run.font.size = Pt(9)
    for row_index, values in enumerate(body):
        cells = table.add_row().cells
        for column_index, value in enumerate(values):
            cell = cells[column_index]
            cell.text = value.replace("**", "")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if row_index % 2:
                set_cell_shading(cell, "F2F5F7")
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if column_index == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            )
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if value.startswith("**"):
                    run.bold = True
    document.add_paragraph()


def add_figure(document: Document, filename: str, caption: str) -> None:
    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(FIGURES / filename), width=Inches(6.25))
    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.keep_with_next = False
    caption_run = caption_paragraph.add_run(caption)
    caption_run.italic = True
    caption_run.font.size = Pt(9)


def add_footer_page_number(document: Document) -> None:
    for section in document.sections:
        paragraph = section.footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        label = paragraph.add_run("HeatShield Türkiye, Data Preparation and Feature Engineering")
        label.font.size = Pt(8)
        tab = OxmlElement("w:ptab")
        for attribute, value in (
            ("alignment", "right"),
            ("relativeTo", "margin"),
            ("leader", "none"),
        ):
            tab.set(qn(f"w:{attribute}"), value)
        paragraph.add_run()._r.append(tab)
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        paragraph._p.append(field)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = document.styles
    for style_name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption"):
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.color.rgb = RGBColor(0, 0, 0)

    normal = styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.space_after = Pt(5)

    title = styles["Title"]
    title.font.size = Pt(18)
    title.font.bold = True
    title.paragraph_format.space_after = Pt(5)
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    subtitle = styles["Subtitle"]
    subtitle.font.size = Pt(11)
    subtitle.font.italic = True

    heading = styles["Heading 1"]
    heading.font.size = Pt(14)
    heading.font.bold = True
    heading.paragraph_format.space_before = Pt(11)
    heading.paragraph_format.space_after = Pt(5)
    heading.paragraph_format.keep_with_next = True


def build_report() -> Path:
    document = Document()
    configure_document(document)

    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    index = 0
    current_section = ""
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("# "):
            document.add_paragraph(line[2:], style="Title")
            subtitle = document.add_paragraph(style="Subtitle")
            subtitle.add_run("Samsung Innovation Campus, Group 13")
            index += 1
            continue
        if line.startswith("## "):
            if current_section in FIGURES_AFTER_SECTION:
                for filename, caption in FIGURES_AFTER_SECTION[current_section]:
                    add_figure(document, filename, caption)
            current_section = line[3:]
            document.add_paragraph(current_section, style="Heading 1")
            index += 1
            continue
        if line.startswith("|"):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                values = [value.strip() for value in lines[index].strip().strip("|").split("|")]
                rows.append(values)
                index += 1
            rows = [rows[0], *rows[2:]]
            add_table(document, rows)
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if not candidate or candidate.startswith("#") or candidate.startswith("|"):
                break
            paragraph_lines.append(candidate)
            index += 1
        paragraph = document.add_paragraph()
        add_inline_markup(paragraph, " ".join(paragraph_lines))

    if current_section in FIGURES_AFTER_SECTION:
        for filename, caption in FIGURES_AFTER_SECTION[current_section]:
            add_figure(document, filename, caption)

    add_footer_page_number(document)
    document.core_properties.title = "HeatShield Türkiye: Data Preparation and Feature Engineering"
    document.core_properties.subject = "Samsung Innovation Campus Group 13"
    document.core_properties.author = "Samsung Innovation Campus Group 13"
    document.core_properties.keywords = "urban heat, Landsat, data preparation, feature engineering"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_report())
