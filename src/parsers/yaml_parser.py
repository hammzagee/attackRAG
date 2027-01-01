import yaml
from pathlib import Path
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .utils import generate_chunk_id


def parse_yaml_file(file_path: Path, category: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")

    # Use safe_load_all to handle multi-document YAML files separated by ---
    docs_raw = list(yaml.safe_load_all(raw))
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    for doc_idx, data in enumerate(docs_raw):
        if data is None:
            continue
        base_meta = {
            "source": str(file_path),
            "format": "yaml",
            "attack_category": category,
            "yaml_doc_index": doc_idx,
        }

        # Top-level dictionary (most config/legend/rule YAML files)
        """
            advisory_metadata:
                id: "AA26-TEST-001"
                severity: "CRITICAL"
        """
        if isinstance(data, dict):
            for key, value in data.items():
                section_yaml = yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True).strip()
                meta = {**base_meta, "top_level_key": str(key)}
                if len(section_yaml) <= chunk_size:
                    chunks.append({"chunk_id": generate_chunk_id(file_path.name, section_yaml),
                                    "data": section_yaml, "metadata": meta})
                else:
                    # If one key's subtree is oversized, split it while keeping key context
                    for sub_text in fallback_splitter.split_text(section_yaml):
                        meta = {**base_meta, "top_level_key": str(key)}
                        chunks.append({"chunk_id": generate_chunk_id(file_path.name, sub_text),
                                       "data": sub_text, "metadata": meta})
        # Top-level list (e.g., a list of attack types or entries)
            """
- indicator_type: "md5"
                value: "c5d712f82d5d37bb284acd4468ab3533"
- indicator_type: "email"
                value: "rsahelp@protonmail.com"
            """
        elif isinstance(data, list):
            for item_idx, item in enumerate(data):
                item_yaml = yaml.safe_dump(item, sort_keys=False, allow_unicode=True).strip()
                meta = {**base_meta, "item_index": item_idx}
                if len(item_yaml) <= chunk_size:
                    chunks.append({"chunk_id": generate_chunk_id(file_path.name, item_yaml),
                                "data": item_yaml, "metadata": meta})
                else:
                    for sub_text in fallback_splitter.split_text(section_yaml):
                        meta = {**base_meta, "item_index": item_idx}
                        chunks.append({"chunk_id": generate_chunk_id(file_path.name, sub_text),
                                       "data": sub_text, "metadata": meta})
        # Scalar / unusual YAML root (not list or dict)
        else:
            chunks.append({"chunk_id": generate_chunk_id(file_path.name, str(data)),
                           "data": str(data), "metadata": base_meta})
    return chunks