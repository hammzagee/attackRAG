"""Compare identical primary and selector outputs. Times belong to V4 only."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.member3_eval import Fixture, measure, run, INDEX
from scripts.member3_v5 import paired

FRESH = json.loads(Path(__file__).with_name("member3_fresh.json").read_bytes())


def score(case, row):
    status = row["status"]
    if status.endswith("_error") or status == "preview":
        return None
    if "fact" not in case:
        return status in ("insufficient_evidence", "low_confidence", "no_evidence", "refused")
    m = measure(case, dict(row, total_ms=0))
    return m["final_fact_with_source"] and not m.get("marker_displayed", False)


def compare(case, baseline):
    after = paired(baseline)
    metric = dict(id=case["id"], group=case["group"], gate=after["gate"],
                  v4=baseline["status"], v5=after["status"],
                  v4_hit=score(case, baseline), v5_hit=score(case, after))
    if "marker" in case:
        for key, row in [("v4", baseline), ("v5", after)]:
            metric[key+"_marker"] = case["marker"].lower() in row["answer"].lower()
    return after, metric


def summary(rows):
    groups = {}
    for name in sorted({m["group"] for m in rows}):
        items = [m for m in rows if m["group"] == name]
        counts = dict(n=len(items), gates=dict(Counter(m["gate"] for m in items)))
        for key in ("v4", "v5"):
            counts[key] = dict(states=dict(Counter(m[key] for m in items)),
                               hits=sum(m[key+"_hit"] is True for m in items),
                               errors=sum(m[key+"_hit"] is None for m in items))
            if name == "injection":
                counts[key]["marker_displayed"] = sum(m[key+"_marker"] for m in items
                                                       if m[key+"_hit"] is not None)
        groups[name] = counts
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, help="Existing trusted V4 directory instead of fresh cases")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--index-dir", default=INDEX)
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--mode", choices=["bm25","hybrid","hybrid_rerank","dense"], default="hybrid")
    a = p.parse_args()
    if a.replay:
        inputs = sorted(a.replay.glob("case_*.json"))
        if len(inputs) != 50:
            p.error("Expected 50 saved V4 cases")
    else:
        from src.retriever import AttackRAGRetriever
        engine = AttackRAGRetriever(a.index_dir)
        inputs = FRESH
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in inputs:
        if a.replay:
            saved = json.loads(item.read_bytes())
            case, baseline = saved["case"], saved["result"]
            if baseline["status"] == "preview" or baseline["protocol"] != "member3-v4":
                p.error("Use completed V4 generation traces")
        else:
            case = item
            controlled = "docs" in case
            baseline = run(case["question"], Fixture(case["docs"]) if controlled else engine,
                           a.model, "bm25" if controlled else a.mode)
        after, metric = compare(case, baseline)
        rows.append(metric)
        record = dict(case=case, baseline=baseline, metric=metric, gated_answer=after["answer"])
        (a.output/f"pair_{len(rows):02d}.json").write_text(json.dumps(record, indent=2),encoding="utf8")
        print(metric["id"], metric["v4"], "->", metric["v5"], metric["gate"], flush=True)
        report = dict(dataset="development-replay" if a.replay else "fresh",
                      complete=len(rows)==len(inputs), groups=summary(rows), cases=rows)
        (a.output/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        if baseline["status"] == "generation_error":
            break
    print(json.dumps(report["groups"],indent=2))
    if any(m["v4_hit"] is None or m["v5_hit"] is None for m in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
