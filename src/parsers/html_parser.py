from pathlib import Path
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from langchain_text_splitters import HTMLSemanticPreservingSplitter

from .utils import generate_chunk_id


def unwrap_inline(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with(" ")
    for tag in soup.find_all(["b", "i", "u", "em", "strong", "span", "sup", "sub",
                              "font", "mark", "code", "abbr", "small", "cite",
                              "kbd", "time"]):
        if tag.find_parent("pre") is None:
            tag.unwrap()
    return str(soup)


def parse_html(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    # splits using semantic boundaries defined (in this case h1 and h2)
    # if a single chunk contains chars > `max_chunk_size`, it will be split recursively until it fits within the chunk size
    semantic_splitter = HTMLSemanticPreservingSplitter(
        headers_to_split_on=[
            ("h1", "h1"),
            ("h2", "h2"),
            # ("h3", "h3"),
        ],
        preserve_links=False, # links will be converted to .md format and preserved
        max_chunk_size=chunk_size,
        chunk_overlap=overlap,
        elements_to_preserve=["table", "ul", "ol", "pre", "code"],
        denylist_tags=["script", "style", "head", "nav", "footer", "aside", "noscript"], # strip unwanted tags (noise)
    )
    text = unwrap_inline(text) # semantic splitter re-arranges some tag contents for some reason, so remove them first
    chunks = semantic_splitter.split_text(text)
    final = [{
            "chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
            "data": chunk.page_content,
            "metadata": {
                "source_file": file_path.name,
                "headers": chunk.metadata,
                "format": "html",
                "attack_category": category
            }
        } for idx, chunk in enumerate(chunks)]
    return final