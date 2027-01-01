import re
import os
from pathlib import Path
from typing import List, Dict, Any
import pymupdf  # pymupdf lib
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

from .utils import generate_chunk_id


def _parse_md(md: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    headers = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
        ("######", "Header 6"),
    ]
    # don't strip headers from the content, an alternative is to strip and later prepend the headers to the chunk
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
    sections = header_splitter.split_text(md)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # Max characters per chunk
        chunk_overlap=overlap,  # Characters of overlap between chunks
        length_function=len,
    )
    chunks = splitter.split_documents(sections)
    return chunks


def _clean_pdf_text(md):
    # 1. Formatting tags only, so <script> and similar examples survive
    md = re.sub(r"<br\s*/?>", " ", md, flags=re.IGNORECASE)
    md = re.sub(r"<sup>.*?</sup>", "", md, flags=re.IGNORECASE | re.DOTALL)
    md = re.sub(r"</?(?:mark|sub|span|div|p|b|i|u|em|strong|font)\b[^<>]*>", "", md, flags=re.IGNORECASE)
    # 2. Footnote lines: optional space between number and URL (including defanged hxxp/hxxps)
    md = re.sub(r"(?m)^\s*>\s*\d+\s*(?:h(?:tt|xx)ps?://\S+|\[.*?\]\(h(?:tt|xx)ps?://\S+\)).*$\n?", "", md)
    # 3. Page numbers and TLP banner/footer lines (even with a report title prefix)
    md = re.sub(r"(?m)^\s*\*{0,2}\d{1,4}\*{0,2}\s*$\n?", "", md)
    md = re.sub(r"(?m)^.*TLP:\s?(?:CLEAR|WHITE|GREEN|AMBER)(?:\+STRICT)?[\s*_|-]*$\n?", "", md)
    # 4. Links: keep the label
    md = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", md)
    # 5. Bold and italics, within one line
    md = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"\1", md)
    md = re.sub(r"(?<![\w*./\\])\*(?![\s*./\\])([^*\n]+?)(?<![\s./\\])\*(?![\w*./\\])", r"\1", md)
    # 6. Spacing ("run .env" stays as it is)
    md = re.sub(r" +([.,;:])(?=\s|$)", r"\1", md)
    md = re.sub(r"(?<=\S)[ \t]{2,}", " ", md)
    return md


def clean_pdf_markdown(md):
    """Run before splitting. Keeps # headings and leaves code untouched."""
    parts = re.split(r"(```.*?```|`[^`\n]+`)", md, flags=re.DOTALL)
    md = "".join(p if i % 2 else _clean_pdf_text(p) for i, p in enumerate(parts))
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def parse_markdown(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    md = file_path.read_text(encoding="utf-8", errors="ignore")
    chunks = _parse_md(md, chunk_size, overlap)
    final = [{
                "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
                "data": chunk.page_content,
                "metadata": {
                    "source": file_path.name,
                    "headers": chunk.metadata,
                    "format": "markdown",
                    "attack_category": category
                }
            } for idx, chunk in enumerate(chunks)]
    return final


# PDF Parser (Reports & Advisories: ENISA, Verizon DBIR, CISA)
def parse_pdf(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    # open the pdf and convert it to markdown
    with pymupdf.open(str(file_path)) as doc:
        USE_OCR = os.getenv("USE_OCR", "1") != "0"
        md = clean_pdf_markdown(doc.to_markdown(use_ocr=USE_OCR))

    chunks = _parse_md(md, chunk_size, overlap)
    final = [{
                "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
                "data": chunk.page_content,
                "metadata": {
                    "source": file_path.name,
                    "headers": chunk.metadata,
                    "format": "pdf",
                    "attack_category": category
                }
            } for idx, chunk in enumerate(chunks)]
    return final