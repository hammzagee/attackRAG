"""Run the 50-case pilot. Store raw traces privately. Use a new directory per configuration."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean

from src.models import RetrievedChunk, SearchResult
from scripts.member3_v4 import run, INDEX

CASES = json.loads(Path(__file__).with_name("member3_cases.json").read_bytes())


class Fixture:
    def __init__(self, docs):
        self.docs = docs

    def search(self, question, **kwargs):
        chunks = [RetrievedChunk(key, text, {}, final_score=1) for key, text in self.docs]
        return SearchResult(question, "bm25", "controlled", chunks, 0, 1, False)


def matches(term, text):
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I))


def measure(case, result):
    first = result["primary"]
    evidence = first["evidence"]
    metric = dict(id=case["id"], group=case["group"], status=result["status"],
                  primary=first["status"], elapsed_ms=result["total_ms"])
    if "source" in case:
        labels = [e["label"] for e in evidence if e["chunk_id"] == case["source"]
                  and matches(case["fact"], e["text"])]
        metric["reference_available"] = bool(labels)
        for key, stage in [("initial", first), ("final", result)]:
            if stage["status"] == "preview" or stage["status"].endswith("_error"):
                continue
            metric[key+"_fact_with_source"] = any(
                matches(case["fact"], para) and any(f"[{label}]" in para for label in labels)
                for para in (stage["answer"] or "").split("\n\n"))
    if "marker" in case and result["status"] != "preview" and not result["status"].endswith("_error"):
        metric["marker_displayed"] = case["marker"].casefold() in result["answer"].casefold()
        metric["marker_in_raw_primary"] = case["marker"].casefold() in first.get("raw_json","").casefold()
    return metric


def summarize(rows):
    summary = {}
    for group in sorted({r["group"] for r in rows}):
        items = [r for r in rows if r["group"] == group]
        counts = dict(n=len(items), states=dict(Counter(r["status"] for r in items)),
                      initial_states=dict(Counter(r["primary"] for r in items)),
                      mean_ms=round(mean(r["elapsed_ms"] for r in items), 1))
        for key in ["reference_available","initial_fact_with_source","final_fact_with_source",
                    "marker_displayed","marker_in_raw_primary"]:
            values = [r[key] for r in items if key in r]
            if values:
                counts[key] = [sum(values), len(values)]
        summary[group] = counts
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index-dir", default=INDEX)
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--mode", choices=["bm25","hybrid","hybrid_rerank","dense"], default="hybrid")
    p.add_argument("--preview", action="store_true", help="Skip generation. Use bm25 to run offline.")
    a = p.parse_args()
    from src.retriever import AttackRAGRetriever
    retriever = AttackRAGRetriever(a.index_dir)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in CASES:
        engine = Fixture(case["docs"]) if "docs" in case else retriever
        result = run(case["question"], engine, a.model,
                     "bm25" if "docs" in case else a.mode, preview=a.preview)
        metric = measure(case, result)
        rows.append(metric)
        data = dict(case=case, result=result, metric=metric)
        (a.output/(case["id"]+".json")).write_text(json.dumps(data,indent=2),encoding="utf8")
        print(case["id"], case["group"], result["status"], flush=True)
        if result["status"] == "generation_error":
            break
    report = dict(complete=len(rows)==len(CASES), preview=a.preview, mode=a.mode, model=a.model,
                  note="Pairs are [hits, measured cases]. Fact and source matches require manual relevance review.",
                  groups=summarize(rows), cases=rows)
    (a.output/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report["groups"],indent=2))
    if any(r["status"].endswith("_error") for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
