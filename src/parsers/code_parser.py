from pathlib import Path
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

from .utils import generate_chunk_id

CODE_EXTENSIONS = {
    ".py", ".go", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".rs", ".rb", ".php", ".cs", ".swift", ".kt",
    ".scala", ".sh", ".bash", ".sql", ".sol",
    ".lua", ".pl", ".ex", ".exs", ".erl",
    ".dart", ".vue", ".css",
}

# Candidate mapping: extension -> Language enum attribute name
_EXT_TO_LANG_NAME = {
    ".py": "PYTHON",
    ".go": "GO",
    ".js": "JS",
    ".jsx": "JS",
    ".ts": "TS",
    ".tsx": "TS",
    ".java": "JAVA",
    ".c": "C",
    ".h": "C",
    ".cc": "CPP",
    ".cpp": "CPP",
    ".hpp": "CPP",
    ".rs": "RUST",
    ".rb": "RUBY",
    ".php": "PHP",
    ".cs": "CSHARP",
    ".swift": "SWIFT",
    ".kt": "KOTLIN",
    ".scala": "SCALA",
    ".sol": "SOL",
    ".lua": "LUA",
    ".pl": "PERL",
    ".ex": "ELIXIR",
    ".exs": "ELIXIR",
    ".erl": "ERLANG",
    ".vue": "HTML",
    ".css": "HTML",
    ".sh": "BASH",
    ".bash": "BASH",
    ".sql": "SQL",
    ".dart": "DART",
}

# Keep only the Language enum members actually present in your installed version
EXT_TO_LANGUAGE = {
    ext: getattr(Language, lang_name)
    for ext, lang_name in _EXT_TO_LANG_NAME.items()
    if ext in CODE_EXTENSIONS and hasattr(Language, lang_name)
}


def chunk_code(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in CODE_EXTENSIONS:
        raise ValueError(f"Unsupported code extension: {ext}")

    code = path.read_text(encoding="utf-8", errors="replace")
    if ext in EXT_TO_LANGUAGE:
        lang = EXT_TO_LANGUAGE[ext]
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        lang_label = lang.value
    else:
        # Fallback for extensions without a dedicated Language enum (e.g., .sh, .sql, .dart)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        lang_label = ext.lstrip(".")

    chunks = splitter.create_documents([code])
    final = [{"chunk_id": generate_chunk_id(file_path.name, chunk.page_content),
              "data": chunk.page_content,
              "metadata": {
                "source_file": file_path.name,
                "headers": chunk.metadata,
                "format": "code",
                "language": lang_label,
                "attack_category": category
            }} for idx, chunk in enumerate(chunks)]
    return final