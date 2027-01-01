import sys
import json
import hashlib
import os
import signal
import sqlite3
import argparse
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.parsers import PARSERS, parse_file

DEFAULT_CHUNKS_PATH = "res/processed_chunks.json"
DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_CHUNKS_REQUESTED = 5
DEFAULT_OVERLAP_RATIO = 0.12

PIPELINE_VERSION = 1  # bump when parser logic changes, to force re-chunking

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
