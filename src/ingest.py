import sys
import json
import yaml
import hashlib
import os
import signal
import sqlite3
import sys
import argparse
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional
import pymupdf  # pymupdf lib
from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter,\
    MarkdownHeaderTextSplitter, HTMLSemanticPreservingSplitter, Language

DEFAULT_CHUNKS_PATH = "res/processed_chunks.json"
DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_CHUNKS_REQUESTED = 5
DEFAULT_OVERLAP_RATIO = 0.12

PIPELINE_VERSION = 1  # bump when parser logic changes, to force re-chunking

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

def parse_file(path, category, chunk_size, overlap):
    return PARSERS[path.suffix.lower()](path, category, chunk_size, overlap)

def calculate_chunk_size(context_window: int, chunks_requested: int, prompt_overhead: int = 1200,
    answer_reserve: int = 1500, chunk_overhead: int = 50, embedding_max_tokens: Optional[int] = None,
    chars_per_token: float = 4.0) -> int:
    if context_window <= 0:
        raise ValueError("Context window must be positive.")
    if chunks_requested <= 0:
        raise ValueError("Chunks requested must be positive.")
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive.")

    reserved = prompt_overhead + answer_reserve
    available = context_window - reserved
    if available <= 0:
        raise ValueError("Prompt and answer reservations exceed context window.")

    # Account for separators, metadata and formatting around chunks.
    per_chunk_tokens = (available // chunks_requested) - chunk_overhead
    if per_chunk_tokens <= 0:
        raise ValueError("Not enough context remaining for the requested number of chunks.")
    # Embedding model is an additional constraint.
    if embedding_max_tokens is not None:
        if embedding_max_tokens <= 0:
            raise ValueError("Embedding limit must be positive.")
        per_chunk_tokens = min(per_chunk_tokens, embedding_max_tokens)
    return int(per_chunk_tokens * chars_per_token)

def generate_chunk_id(source: str, text: str) -> str:
    """Generates a deterministic 32-character chunk ID with a source prefix."""
    digest = hashlib.md5(f"{source}_{text[:64]}".encode("utf-8")).hexdigest()[:8]
    stem = Path(source).stem[:23].ljust(23, "_")
    return f"{stem}_{digest}"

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

def _parse_md(md :str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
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
        md = doc.to_markdown()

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

def _emit_chunks(content: str, base_meta: Dict[str, Any], path: Path, max_chunk_size: int, overlap: int = 100) -> List[Dict[str, Any]]:
    content = content.strip()
    if not content:
        return []

    if len(content) <= max_chunk_size:
        return [{"chunk_id": generate_chunk_id(path.name, content), "data": content, "metadata": {**base_meta}}]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: List[Dict[str, Any]] = []
    for sub_idx, sub_text in enumerate(splitter.split_text(content)):
        meta = {**base_meta}
        out.append({"chunk_id": generate_chunk_id(path.name, sub_text), "data": sub_text, "metadata": meta})
    return out


def chunk_json(file_path: Path,category: str,max_chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))

    # 1. STIX 2.1 Bundle (MITRE ATT&CK, CISA STIX JSON)
    if isinstance(data, dict) and data.get("type") == "bundle" and "objects" in data:
        return _parse_stix_bundle(data, file_path, category, max_chunk_size, overlap)

    # CISA Known Exploited Vulnerabilities (KEV) Catalog
    if isinstance(data, dict) and "catalogVersion" in data and "vulnerabilities" in data:
        return _parse_cisa_kev(data, file_path, category, max_chunk_size, overlap)

    # 2. NVD CVE 2.0 Feed
    if isinstance(data, dict) and "vulnerabilities" in data:
        return _parse_nvd_feed(data, file_path, category, max_chunk_size, overlap)

    # 3. MISP Event JSON
    if isinstance(data, dict) and "Event" in data and isinstance(data["Event"], dict):
        return _parse_misp_event(data["Event"], file_path, category, max_chunk_size, overlap)

    # 3. Fallback: generic JSON via RecursiveJsonSplitter
    return _parse_generic_json(data, file_path, category, max_chunk_size, min(200, max_chunk_size))

def _parse_cisa_kev(data: Dict[str, Any], path: Path, category: str, 
                    chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    catalog_version = data.get("catalogVersion", "")

    for entry in data.get("vulnerabilities", []):
        cve_id = entry.get("cveID", "UNKNOWN")
        vendor = entry.get("vendorProject", "")
        product = entry.get("product", "")
        name = entry.get("vulnerabilityName", "")
        desc = entry.get("shortDescription", "")
        action = entry.get("requiredAction", "")
        ransomware = entry.get("knownRansomwareCampaignUse", "Unknown")
        cwes = entry.get("cwes", [])
        notes = entry.get("notes", "")

        lines = [
            f"CISA KEV: {cve_id} — {name}",
            f"Vendor/Product: {vendor} / {product}",
            f"Date Added: {entry.get('dateAdded', '')} | Due Date: {entry.get('dueDate', '')}",
            f"Known Ransomware Campaign Use: {ransomware}",
        ]
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if action:
            lines.append(f"Required Action:\n{action}")
        if notes:
            lines.append(f"References:\n{notes}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "cisa_kev",
            "attack_category": category,
            "catalog_version": catalog_version,
            "cve_id": cve_id,
            "vendor": vendor,
            "product": product,
            "known_ransomware": ransomware,
        }
        if cwes:
            meta["cwes"] = cwes
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks

def _parse_misp_event(event: Dict[str, Any], path: Path, category: str, 
                      chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    threat_levels = {"1": "High", "2": "Medium", "3": "Low", "4": "Undefined"}
    tags = [t.get("name", "") for t in event.get("Tag", []) if t.get("name")]
    org_name = event.get("Orgc", {}).get("name", "Unknown")

    lines = [
        f"MISP Event: {event.get('info', 'Untitled')}",
        f"Date: {event.get('date', 'Unknown')} | Threat Level: {threat_levels.get(str(event.get('threat_level_id')), 'Unknown')}",
        f"Source Org: {org_name}",
    ]
    if tags:
        lines.append(f"Tags: {', '.join(tags)}")

    # Extract IOC Attributes if present
    attributes = event.get("Attribute", [])
    if attributes:
        lines.append("\nIndicators / Attributes:")
        for attr in attributes:
            a_type = attr.get("type", "unknown")
            a_cat = attr.get("category", "")
            a_val = attr.get("value", "")
            comment = f" ({attr['comment']})" if attr.get("comment") else ""
            lines.append(f"- [{a_cat} | {a_type}] {a_val}{comment}")

    content = "\n".join(lines).strip()
    meta: Dict[str, Any] = {
        # "id": generate_chunk_id(path.name, event.get("uuid") or content),
        "source": str(path),
        "format": "misp",
        "attack_category": category,
        "misp_uuid": event.get("uuid", ""),
        "date": event.get("date", ""),
        "threat_level": threat_levels.get(str(event.get("threat_level_id")), "Unknown"),
        "org": org_name,
        "tags": tags,
    }
    return _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)


def _parse_stix_bundle(data: Dict[str, Any], path: Path, category: str, 
                       chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    # Skip noisy boilerplate types unless you specifically need them
    skip_types = {"marking-definition", "relationship"}

    for obj in data.get("objects", []):
        stix_type = obj.get("type", "unknown")
        if stix_type in skip_types:
            continue

        stix_id = obj.get("id", "")
        name = obj.get("name") or obj.get("pattern") or stix_id
        description = obj.get("description", "")

        # Extract MITRE ATT&CK ID (e.g., T1059.001) if present
        external_refs = obj.get("external_references", [])
        mitre_id = next(
            (
                ref.get("external_id")
                for ref in external_refs
                if ref.get("source_name") in {"mitre-attack", "capec"}
                and ref.get("external_id")
            ),
            None,
        )

        # Build clean, embedding-friendly text
        lines = [f"STIX Type: {stix_type}", f"Name: {name}"]
        if mitre_id:
            lines.append(f"External ID: {mitre_id}")
        if obj.get("pattern"):
            lines.append(f"Indicator Pattern: {obj['pattern']}")
        if description:
            lines.append(f"Description:\n{description}")
        if obj.get("kill_chain_phases"):
            phases = ", ".join(p.get("phase_name", "") for p in obj["kill_chain_phases"])
            lines.append(f"Kill Chain Phases: {phases}")
        if obj.get("x_mitre_platforms"):
            lines.append(f"Platforms: {', '.join(obj['x_mitre_platforms'])}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "stix2.1",
            "attack_category": category,
            "stix_type": stix_type,
            "stix_id": stix_id,
        }
        if mitre_id:
            meta["mitre_id"] = mitre_id
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_nvd_feed(data: Dict[str, Any], path: Path, category: str, 
                       chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []

    for entry in data.get("vulnerabilities", []):
        cve = entry.get("cve", {})
        cve_id = cve.get("id", "UNKNOWN")

        # Grab English description
        descriptions = cve.get("descriptions", [])
        desc = next((d.get("value", "") for d in descriptions if d.get("lang") == "en"),"")

        # Extract CVSS v3.1 (fallback to v3.0 / v2)
        metrics = cve.get("metrics", {})
        cvss_score = None
        severity = None
        vector = None
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            metric_list = metrics.get(key)
            if metric_list:
                cvss_data = metric_list[0].get("cvssData", {})
                cvss_score = cvss_data.get("baseScore")
                severity = cvss_data.get("baseSeverity") or metric_list[0].get("baseSeverity")
                vector = cvss_data.get("vectorString")
                break

        # Extract CWE IDs
        cwes = []
        for weakness in cve.get("weaknesses", []):
            for wd in weakness.get("description", []):
                if wd.get("lang") == "en" and wd.get("value"):
                    cwes.append(wd["value"])

        # Top reference URLs (capped so references don't bloat the chunk)
        refs = [r.get("url") for r in cve.get("references", [])[:5] if r.get("url")]

        lines = [f"CVE ID: {cve_id}"]
        if cvss_score is not None:
            lines.append(f"CVSS: {cvss_score} ({severity}) | Vector: {vector}")
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if refs:
            lines.append("References:\n" + "\n".join(f"- {u}" for u in refs))

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "nvd_cve",
            "attack_category": category,
            "cve_id": cve_id,
        }
        if cvss_score is not None:
            meta["cvss_score"] = cvss_score
        if severity:
            meta["severity"] = severity
        if cwes:
            meta["cwes"] = cwes

        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_generic_json(data: Any, path: Path, category: str, max_chunk_size: int, min_chunk_size: int) -> List[Dict[str, Any]]:
    splitter = RecursiveJsonSplitter(max_chunk_size=max_chunk_size, min_chunk_size=min_chunk_size)
    chunks: List[Dict[str, Any]] = []
    items = data if isinstance(data, list) else [data]

    for item_idx, item in enumerate(items):
        sub_chunks = (
            splitter.split_json(json_data=item, convert_lists=True)
            if isinstance(item, dict)
            else [item]
        )
        for _, chunk_obj in enumerate(sub_chunks):
            content = json.dumps(chunk_obj, indent=2, ensure_ascii=False)
            chunks.append({
                "chunk_id": generate_chunk_id(path.name, content),
                "data": content,
                "metadata": {
                    "source": str(path),
                    "format": "json",
                    "attack_category": category,
                    "item_index": item_idx,
                },
            })
    return chunks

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
        preserve_links=True, # links will be converted to .md format and preserved
        max_chunk_size=chunk_size,
        chunk_overlap=overlap,
        elements_to_preserve=["table", "ul", "ol", "pre", "code"],
        denylist_tags=["script", "style", "head", "nav", "footer", "aside", "noscript"], # strip unwanted tags (noise)
    )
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


PARSERS = {
    ".pdf": parse_pdf, ".json": chunk_json,
    ".yaml": parse_yaml_file, ".yml": parse_yaml_file,
    ".md": parse_markdown, ".markdown": parse_markdown,
    ".html": parse_html, ".htm": parse_html,
    **{ext: chunk_code for ext in CODE_EXTENSIONS},
}


def _fingerprint(path, chunk_size, overlap):
    digest = hashlib.sha256(f"{PIPELINE_VERSION}|{path}|{chunk_size}|{overlap}|".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _category(path, root):
    return path.parent.name if path.parent != root else "general"


def _restore(db, output, wanted):
    """Rewrite output with only the intact chunks of unchanged files."""
    if not output.is_file() or output.stat().st_size == 0:
        with db:
            db.execute("DELETE FROM files") # delete all entries if the db file exists but the chunk file is empty
    rows = db.execute("SELECT key, fingerprint, start, length, checksum, chunks FROM files").fetchall()
    kept, used_ids, position = [], set(), 0
    tmp = output.with_name(output.name + ".tmp")
    with open(tmp, "wb") as dst:
        if rows and output.is_file():
            with open(output, "rb") as src:
                for key, fp, start, length, checksum, n in rows:
                    if wanted.get(key) != fp: # check if the fingerprint exists
                        continue
                    # find the block in the output_file and compute checksum, if it doesn't match, the source file is parsed again
                    src.seek(start)
                    block = src.read(length)
                    if len(block) != length or hashlib.sha256(block).hexdigest() != checksum:
                        continue
                    dst.write(block)
                    used_ids.update(json.loads(line)["chunk_id"] for line in block.split(b"\n") if line)
                    kept.append((key, fp, position, length, checksum, n))
                    position += length
        dst.flush() # write to OS cache
        os.fsync(dst.fileno()) # write to disk
    os.replace(tmp, output) # delete the old file and rename the 'tmp' file to the output file
    # delete all entries and insert the unchanged files' info
    with db:
        db.execute("DELETE FROM files")
        db.executemany("INSERT INTO files VALUES (?,?,?,?,?,?)", kept)
    return {row[0]: row[5] for row in kept}, used_ids


@dataclass(frozen=True)
class IngestResult:
    count: int
    errors: tuple[str, ...]
    empty_files: tuple[str, ...]
    interrupted: int = 0  # signal number, 0 if the run completed


def ingest_directory(data_dir, output_path, chunk_size, overlap, parse_file, extensions) -> IngestResult:
    """parse_file(path, category, chunk_size, overlap) returns a list of chunk dicts."""
    root, output = Path(data_dir), Path(output_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist or is not a directory.")
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    output.parent.mkdir(parents=True, exist_ok=True) # mkdir -p with error suppression

    errors, empty_files, wanted, todo = [], [], {}, []
    stop = []

    def on_signal(signum, _frame):
        if stop:  # second signal: quit now
            os._exit(128 + signum)
        stop.append(signum)
        print("\n[STOP] Finishing the current file (signal again to force quit).", file=sys.stderr)

    def fail(path, exc):
        errors.append(f"{path}: {exc}")
        print(f"[ERROR] {path}: {exc}", file=sys.stderr)

    # register signal handlers
    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)} # ctrl+c, kill ,ctrl+\
    try:
        for path in sorted(root.rglob("*")):
            if stop:
                return IngestResult(0, tuple(errors), (), stop[0])
            if (not path.is_file() or path.suffix.lower() not in extensions
                    or path.resolve() == output.resolve()
                    or (path.suffix.lower() == ".json" and path.name.startswith("benchmark_"))):
                continue
            try:
                # compute the hash of a file and put it into a list
                key = path.relative_to(root).as_posix() # get the relative path of the file from its root_dir
                wanted[key] = _fingerprint(path, chunk_size, overlap)
                todo.append((key, path))
            except OSError as exc:
                fail(path, exc)

        with closing(sqlite3.connect(output.with_name(output.name + ".state.db"))) as db:
            # open/create db: one row per finished file
            # key: rel_path primary key, fingerprint: sha256 containing rel_path+chunk_size+overlap
            # start: start posn in the final processed chunk file
            # length: size of the block (after all chunks are joined with '\n')
            # checksum: sha256 of the block
            # chunks: num of chunks it contains
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS files (key TEXT PRIMARY KEY, fingerprint TEXT,"
                           " start INTEGER, length INTEGER, checksum TEXT, chunks INTEGER)")
            done, used_ids = _restore(db, output, wanted)
            count = sum(done.values())
            if done:
                print(f"[RESUME] Skipping {len(done)} already chunked files ({count} chunks).")
            todo = [(k, p) for k, p in todo if k not in done]

            with open(output, "ab") as out:
                def commit(key, path, chunks):
                    nonlocal count
                    lines = []
                    for chunk in chunks:
                        base, n = chunk["chunk_id"], 1
                        while chunk["chunk_id"] in used_ids:
                            n += 1
                            chunk["chunk_id"] = f"{base}#{n}"
                        used_ids.add(chunk["chunk_id"])
                        lines.append(json.dumps(chunk, ensure_ascii=False) + "\n")
                    block = "".join(lines).encode("utf-8")
                    start = out.seek(0, os.SEEK_END) # start writing from this pos
                    out.write(block)
                    out.flush()
                    os.fsync(out.fileno())  # data on disk BEFORE it is marked done
                    with db:
                        # store one entry for each file with the file's checksum, 
                        # its start posn in the processed output file and num chunks it contains
                        db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?)",
                                   (key, wanted[key], start, len(block),
                                    hashlib.sha256(block).hexdigest(), len(chunks)))
                    count += len(chunks)
                    if not chunks:
                        empty_files.append(str(path))
                        print(f"[WARNING] {path}: no chunks produced.", file=sys.stderr)
                    print(f"[OK] {path}: {len(chunks)} chunks")

                for key, path in todo:
                    if stop:
                        break
                    try:
                        commit(key, path, parse_file(path, _category(path, root), chunk_size, overlap))
                    except Exception as exc:
                        fail(path, exc)
    finally: # restore the old system signals
        for s, handler in previous.items():
            signal.signal(s, handler)

    status = "[STOPPED] Run again to resume." if stop else "[DONE]"
    print(f"\n{status} {count} chunks in {output}")
    return IngestResult(count, tuple(errors), tuple(empty_files), stop[0] if stop else 0)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="RAG knowledge-base ingestion and chunking.")
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Input directory."
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_CHUNKS_PATH,
        help="Output JSONL file (the default retains its historical .json name)."
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW,
        help="Final LLM context window in tokens."
    )
    parser.add_argument(
        "--chunks-requested",
        type=int,
        default=DEFAULT_CHUNKS_REQUESTED,
        help="Number of chunks retrieved for each RAG query."
    )
    parser.add_argument(
        "--prompt-overhead",
        type=int,
        default=1200,
        help="Tokens reserved for instructions and query."
    )
    parser.add_argument(
        "--answer-reserve",
        type=int,
        default=1500,
        help="Tokens reserved for the final LLM response."
    )
    parser.add_argument(
        "--chunk-overhead",
        type=int,
        default=50,
        help="Estimated tokens per retrieved chunk for metadata/separators."
    )
    parser.add_argument(
        "--embedding-max-tokens",
        type=int,
        default=None,
        help="Embedding model maximum input tokens."
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=4.0,
        help="Approximate characters per token."
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP_RATIO,
        help="Overlap ratio relative to chunk size."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Manually override calculated chunk size (characters)."
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=None,
        help="Manually override calculated overlap (characters)."
    )
    parser.add_argument("--skip-pdfs", action="store_true", help="Do not parse PDF files.")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if not 0 <= args.overlap < 1:
        parser.error("--overlap must be between 0 and 1.")
    try:
        calculated_size = calculate_chunk_size(
            context_window=args.context_window,
            chunks_requested=args.chunks_requested,
            prompt_overhead=args.prompt_overhead,
            answer_reserve=args.answer_reserve,
            chunk_overhead=args.chunk_overhead,
            embedding_max_tokens=args.embedding_max_tokens,
            chars_per_token=args.chars_per_token,
        )
        chunk_size = (args.chunk_size if args.chunk_size is not None else calculated_size)
        overlap = (args.overlap_chars if args.overlap_chars is not None else int(chunk_size * args.overlap))
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")
    except ValueError as exc:
        parser.error(str(exc))

    print("\n========== RAG CHUNK CONFIGURATION ==========")
    print(f"LLM context window:       {args.context_window}")
    print(f"Retrieved chunks:         {args.chunks_requested}")
    print(f"Prompt overhead:          {args.prompt_overhead}")
    print(f"Answer reserve:           {args.answer_reserve}")
    print(f"Chunk overhead:           {args.chunk_overhead}")
    print(f"Embedding token limit:    {args.embedding_max_tokens}")
    print(f"Characters per token:     {args.chars_per_token}")
    print(f"Calculated chunk size:    {calculated_size} chars")
    print(f"Final chunk size:         {chunk_size} chars")
    print(f"Overlap:                  {overlap} chars")
    print("==============================================\n")
    
    extensions = set(PARSERS)
    if args.skip_pdfs:
        extensions.discard(".pdf")
    result = ingest_directory(args.data_dir, args.output,
                              chunk_size, overlap, parse_file, extensions)
    if result.interrupted:
        raise SystemExit(128 + result.interrupted)
    if not result.count or result.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()