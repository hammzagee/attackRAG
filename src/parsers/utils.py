import re
import hashlib
from pathlib import Path

PROSE = {"markdown", "pdf", "html"}  # code, JSON and YAML are left untouched

RULES = [
    (r"<!--.*?-->", ""),
    (r"</?(?:br|div|span|p|b|i|u|em|strong|sup|sub|font|mark)\b[^<>]*>", " "),
    (r".*(?:==>|\*\*==>).*intentionally omitted.*", ""),      # PDF picture notes
    (r"!\[([^\]]*)\]\([^)]*\)", r"\1"),                        # images
    (r"\[([^\]]*)\]\((?:https?://|#|mailto:)[^)]*\)", r"\1"),  # links: keep the text
    (r"^\s{0,3}#{1,6}\s+", ""),                                # heading marks
    (r"^\s*\|?[\s:|-]*-{2,}[\s:|-]*\|?\s*$", ""),              # table rules
    (r"^\s*(?:[-*_]\s*){3,}$", ""),                            # horizontal rules
    (r"^(\s*)\*\s+", r"\1- "),                                 # * bullets
    (r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"\1"),                    # bold
    (r"~~(?=\S)(.+?)(?<=\S)~~", r"\1"),
    # italics, without touching wildcards such as *.exe
    (r"(?<![\w*./\\])\*(?![\s*./\\])([^*\n]+?)(?<![\s./\\])\*(?![\w*./\\])", r"\1"),
    (r"(?<![\w])_(?![\s_])([^_\n]+?)(?<![\s_])_(?![\w])", r"\1"),
]

RULES = [(re.compile(p, re.MULTILINE), r) for p, r in RULES]


def generate_chunk_id(source: str, text: str) -> str:
    """Generates a deterministic 32-character chunk ID with a source prefix."""
    digest = hashlib.md5(f"{source}_{text[:64]}".encode("utf-8")).hexdigest()[:8]
    stem = Path(source).stem[:23].strip().ljust(23, "_")
    return f"{stem}_{digest}"


def _clean_prose(text):
    parts = re.split(r"(`[^`\n]+`)", text)  # protect inline code
    for i in range(0, len(parts), 2):
        for pattern, replacement in RULES:
            parts[i] = pattern.sub(replacement, parts[i])
    return "".join(p[1:-1] if i % 2 else p for i, p in enumerate(parts))


def clean(text):
    # Split on fenced blocks, so their contents are never rewritten.
    parts = re.split(r"^```[^\n]*\n(.*?)^```[ \t]*$", text, flags=re.MULTILINE | re.DOTALL)
    parts = [p if i % 2 else _clean_prose(p) for i, p in enumerate(parts)]
    return re.sub(r"\n\s*\n+", "\n\n", "".join(parts)).strip()


def _join(a, b):
    # Don't repeat the overlap that the splitter added.
    for n in range(min(len(a), len(b)), 19, -1):
        if a.endswith(b[:n]):
            return a + b[n:]
    return f"{a}\n\n{b}"


def postprocess(chunks, chunk_size, make_id, min_size=None):
    min_size = min_size or chunk_size // 3
    out = []
    for chunk in chunks:
        meta = chunk["metadata"]
        if meta["format"] not in PROSE:
            out.append(chunk)
            continue
        text = clean(chunk["data"])
        if not any(c.isalnum() for c in text):
            continue
        if meta.get("headers"):
            meta = {**meta, "headers": {k: clean(v) for k, v in meta["headers"].items()}}
        chunk = {**chunk, "data": text, "metadata": meta}
        if out and out[-1]["metadata"]["format"] == meta["format"]:
            previous = out[-1]
            joined = _join(previous["data"], text)
            if min(len(previous["data"]), len(text)) < min_size and len(joined) <= chunk_size:
                old = previous["metadata"].get("headers") or {}
                new = meta.get("headers") or {}
                shared = {k: v for k, v in old.items() if new.get(k) == v}
                out[-1] = {**previous, "data": joined,
                           "metadata": {**previous["metadata"], "headers": shared}}
                continue
        out.append(chunk)
    for chunk in out:
        if chunk["metadata"]["format"] in PROSE:
            name = chunk["metadata"].get("source") or chunk["metadata"].get("source_file")
            chunk["chunk_id"] = make_id(name, chunk["data"])
    return out