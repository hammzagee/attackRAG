from .code_parser import CODE_EXTENSIONS, chunk_code
from .md_pdf_parser import parse_markdown, parse_pdf
from .json_parser import chunk_json
from .yaml_parser import parse_yaml_file
from .html_parser import parse_html
from .utils import generate_chunk_id, postprocess

PARSERS = {
    ".pdf": parse_pdf, ".json": chunk_json,
    ".yaml": parse_yaml_file, ".yml": parse_yaml_file,
    ".md": parse_markdown, ".markdown": parse_markdown,
    ".html": parse_html, ".htm": parse_html,
    **{ext: chunk_code for ext in CODE_EXTENSIONS},
}


def parse_file(path, category, chunk_size, overlap):
    # if path.suffix.lower() != '.pdf' or not "ENISA" in path.name:
    #     return []
    chunks = PARSERS[path.suffix.lower()](path, category, chunk_size, overlap)
    return postprocess(chunks, chunk_size, generate_chunk_id)