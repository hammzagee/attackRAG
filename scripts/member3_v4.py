"""Version 4. Keep the original decision and report quoted evidence separately."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.member3_live import answer, LiveClient
from scripts.member3_replay import replay, Selector
from src.guardrails import Guardrails, PreparedContext, REFUSAL
from src.structured_contract import validate_response

INDEX = "indexes/ollama_nomic/hnsw_default"


def combine(primary, selector, guard):
    result = dict(protocol="member3-v4", primary=primary, fallback=None,
                  answer=primary["answer"], status=primary["status"])
    if primary["status"] != "insufficient_evidence":
        return result
    result["answer"] = REFUSAL
    check = validate_response(primary["structured_response"], primary["evidence"])
    if not (check.get("accepted") and check.get("model_status") == "insufficient_evidence"
            and primary["validation"]["accepted"] and not primary["low_confidence"]):
        result["status"] = "rejected"
        return result
    try:
        selection = replay(primary, selector)
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
        result.update(status="selection_error", error=str(exc))
        return result
    result["fallback"] = selection
    result["status"] = selection["status"]
    if selection["status"] == "selected_quote":
        sources = {e["label"]: e["chunk_id"] for e in primary["evidence"]}
        audit = guard.validate(selection["answer"], PreparedContext("", sources))
        if audit["valid"] and not audit["abstained"]:
            result["answer"] = selection["answer"]
        else:
            result.update(status="rejected", output_errors=audit["errors"])
    return result


def run(question, retriever, model="llama3.2:3b", mode="hybrid", guard=None, preview=False):
    start = perf_counter()
    guard = guard or Guardrails()
    first = answer(question, retriever, LiveClient(model), mode=mode, guard=guard, preview=preview)
    result = combine(first, Selector(model), guard)
    result["total_ms"] = round(1000 * (perf_counter() - start), 2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--index-dir", default=INDEX)
    p.add_argument("--mode", default="hybrid", choices=["hybrid","bm25","dense","hybrid_rerank"])
    p.add_argument("--output", type=Path, help="New private JSON file containing raw model traces")
    a = p.parse_args()
    if a.output and a.output.exists():
        p.error("Use a new output path")
    from src.retriever import AttackRAGRetriever
    row = run(a.question, AttackRAGRetriever(a.index_dir), a.model, a.mode)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x", encoding="utf8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
    print(row["primary"]["status"], "->", row["status"], row["total_ms"], "ms")
    print(row["answer"])
    for e in row["primary"]["evidence"]:
        print(e["label"], e["chunk_id"])
    if row["status"].endswith("_error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
