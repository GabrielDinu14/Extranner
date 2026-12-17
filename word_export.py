import re

from docx import Document
from docx.shared import Pt


def clean_text(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f]", "", text)


def save_to_word(text, path):
    document = Document()

    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for line in clean_text(text).strip().split("\n"):
        document.add_paragraph(line)

    document.save(path)


def save_pages_to_word(pages, path):
    document = Document()

    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for number, text in enumerate(pages, start=1):
        if number > 1:
            document.add_page_break()
        text = clean_text(text).strip()
        if not text:
            document.add_paragraph(f"(page {number}: no text extracted)").runs[0].italic = True
            continue
        for line in text.split("\n"):
            document.add_paragraph(line)

    document.save(path)
