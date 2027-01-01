"""Local answer comparisons. One retrieval per question, no history sent to Ollama."""
import json
import re
from time import perf_counter
from urllib.request import urlopen

from scripts.draft_review import review
from src.structured_contract import LocalSchemaClient

MODES = ("LLM only", "Standard RAG", "Secured RAG")
COMPARE = "Compare all three"
DEFAULT = "llama3.2:3b"


def local_models():
    try:
        with urlopen("http://localhost:11434/api/tags", timeout=2) as response:
            return [m["name"] for m in json.load(response)["models"] if "embed" not in m["name"].lower()]
    except (OSError, KeyError, ValueError, TypeError):
        return []


class PlainClient(LocalSchemaClient):
    def build_request(self, question, evidence):
        messages = [{"role":"user", "content":question}]
        if evidence:
            messages = [
                {"role":"system", "content":"Answer naturally using the supplied passages. Give a useful explanation or numbered steps. "
                 "Write each point on its own line, including any conditions it needs. End each line with its one "
                 "supporting source label such as [S1]. Include supported portions of broad questions. "
                 "If no passage answers the question, say exactly: I cannot answer this question from the available evidence."},
                {"role":"user", "content":json.dumps({"question":question,"evidence":evidence},ensure_ascii=False)}
            ]
        return dict(model=self.model, messages=messages, stream=False, keep_alive="10m",
                    options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=700))


def retrieve(engine, question, settings):
    filters = dict(settings["filters"])
    ids = set(re.findall(r"\bCVE-\d{4}-\d{4,}\b", question.upper()))
    auto = len(ids) == 1 and "cve" not in filters
    if auto:
        filters["cve"] = next(iter(ids))
    def search():
        return engine.search(question, mode=settings["mode"], top_k=settings["top_k"],
                             filters=dict(filters) or None)
    result = search()
    if auto and not result.chunks:
        filters.pop("cve")
        result = search()
    return result, filters


def standard_context(result, question, client):
    selected = []
    for chunk in result.chunks:
        block = dict(label=f"S{len(selected)+1}", chunk_id=chunk.chunk_id,
                     text=re.sub(r"\[S(\d+)\]", r"[document-ref:S\1]", chunk.text),
                     source=chunk.metadata.get("source_file", chunk.metadata.get("source","")))
        messages = client.build_request(question, selected+[block])["messages"]
        if len(json.dumps(messages, ensure_ascii=False).encode()) <= 8192-700-256:
            selected.append(block)
    return selected


def experiment(choice, question, model, settings, loader, notify=lambda msg: None):
    question = question.strip()
    if choice not in (*MODES, COMPARE) or not model.strip() or not 0 < len(question) <= 4000:
        raise ValueError("Enter a model and a question of up to 4,000 characters.")
    modes = MODES if choice == COMPARE else [choice]
    report = dict(question=question, model=model, choice=choice, settings=settings, results={})
    result = None
    retrieval_error = None
    shared = None
    for mode in modes:
        if mode != MODES[0] and result is None and retrieval_error is None:
            notify("Retrieving passages")
            begin = perf_counter()
            try:
                if not settings:
                    raise ValueError("Choose a built index for RAG.")
                result, filters = retrieve(loader(), question, settings)
                report["retrieval"] = dict(filters=filters, low_confidence=bool(result.low_confidence),
                    elapsed_ms=round((perf_counter()-begin)*1000,2),
                    chunks=[dict(chunk_id=c.chunk_id,score=float(c.final_score),text=c.text,
                                 metadata=c.metadata) for c in result.chunks])
            except Exception as exc:
                retrieval_error = str(exc) or type(exc).__name__
        notify("Running " + mode)
        begin = perf_counter()
        try:
            if mode != MODES[0] and retrieval_error:
                raise RuntimeError(retrieval_error)
            client = PlainClient(model)
            if mode == MODES[0]:
                raw, _, body = client.call(question, [])
                if not raw.strip():
                    raise RuntimeError("The model returned an empty answer.")
                row = dict(status="unvalidated", answer=raw, evidence=[], request=body)
            else:
                if shared is None:
                    evidence = standard_context(result, question, client)
                    if evidence:
                        raw, _, body = client.call(question, evidence)
                        if not raw.strip():
                            raise RuntimeError("The model returned an empty answer.")
                        shared = dict(status="unvalidated", answer=raw, evidence=evidence, request=body)
                    else:
                        shared = dict(status="no_evidence", answer="No complete passage available within the context budget.",evidence=[])
                    shared["elapsed_ms"] = round((perf_counter()-begin)*1000,2)
                if mode == MODES[1] or shared["status"] != "unvalidated":
                    row = shared.copy()
                else:
                    notify("Checking the draft against the cited passages")
                    started = perf_counter()
                    row = review(shared["answer"], question, model, shared["evidence"])
                    row["review_ms"] = round((perf_counter()-started)*1000,2)
                    row["draft_ms"] = shared["elapsed_ms"]
                    row["elapsed_ms"] = round(row["draft_ms"] + row["review_ms"],2)
        except Exception as exc:
            row = dict(status="error",error=str(exc) or type(exc).__name__,evidence=[],answer="")
            if mode == MODES[1]:
                shared = row
        row.setdefault("elapsed_ms",round((perf_counter()-begin)*1000,2))
        report["results"][mode] = row
    return report
