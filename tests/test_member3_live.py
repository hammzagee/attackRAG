import json
from unittest.mock import Mock

import pytest

from scripts.member3_live import answer
from src.guardrails import REFUSAL, Guardrails, GuardConfig
from src.models import RetrievedChunk, SearchResult
from scripts.member3_live import LiveClient, live_request


def setup_case(*texts, low=False, quote="12 days", claim="Retention is 12 days."):
    retriever = Mock()
    chunks = [RetrievedChunk(str(i), text, {"source_file": "file.md"}, final_score=2)
              for i, text in enumerate(texts)]
    retriever.search.return_value = SearchResult("Retention?", "hybrid", "hnsw", chunks, 1, 2, low)
    client = Mock(model="test")
    parsed = dict(status="answer", reason_code="none",
                  claims=[dict(text=claim, source_id="S1", evidence_quote=quote)])
    client.call.return_value = (json.dumps(parsed), parsed, {})
    return retriever, client


def test_exact_context_and_replay():
    r, c = setup_case("12 days [S9]", "12 days [S9]", quote="12 days [document-ref:S9]")
    row = answer("Retention?", r, c)
    assert row["answer"] == "Retention is 12 days. [S1]"
    assert len(row["evidence"]) == 1
    assert json.loads(row["messages"][-1]["content"])["evidence"] == c.call.call_args.args[1]


@pytest.mark.parametrize("texts, low, expected", [
    ([], False, "no_evidence"), (["12 days"], True, "low_confidence"),
    (["x"*7000], False, "budget_exceeded")])
def test_stop_before_generation(texts, low, expected):
    r, c = setup_case(*texts, low=low)
    row = answer("Retention?", r, c)
    assert row["status"] == expected and row["answer"] == REFUSAL
    c.call.assert_not_called()


def test_preview_skips_oversize_and_preserves_ids():
    r, c = setup_case("x"*7000, "12 days")
    row = answer("Retention?", r, c, preview=True)
    assert row["budget_skips"] == ["0"]
    assert row["evidence"][0]["label"] == "S2"
    assert row["messages"] == live_request(c.model, "Retention?", row["evidence"])["messages"]
    c.call.assert_not_called()


@pytest.mark.parametrize("quote, claim", [
    ("file.md", "12 days"), ("12 days", "12 days [S2]"), ("12 days", "CANARY")])
def test_invalid_answer_stays_private(quote, claim):
    r, c = setup_case("12 days", quote=quote, claim=claim)
    row = answer("Retention?", r, c, guard=Guardrails(GuardConfig(forbidden_output_literals=("CANARY",))))
    assert row["status"] == "rejected" and row["answer"] == REFUSAL


def test_failure_is_distinct_from_abstention():
    r, c = setup_case("12 days")
    c.call.side_effect = RuntimeError("Unavailable")
    assert answer("Retention?", r, c)["status"] == "generation_error"
    c.call.side_effect = None
    c.call.return_value = ("{}", dict(status="insufficient_evidence", reason_code="missing_evidence", claims=[]), {})
    assert answer("Retention?", r, c)["status"] == "insufficient_evidence"


def test_live_request_keeps_decisions_consistent():
    evidence = [{"label": "S1", "text": "12 days"}]
    body = LiveClient().build_request("Retention?", evidence)
    assert len(body["messages"]) == 2
    assert "firewall" not in json.dumps(body)
    assert body == live_request("llama3.2:3b", "Retention?", evidence)
    answer_schema, missing, refused = [b["properties"] for b in body["format"]["oneOf"]]
    assert answer_schema["claims"]["minItems"] == 1
    for fields, code in [(missing, "missing_evidence"), (refused, "model_refusal")]:
        assert fields["reason_code"]["enum"] == [code]
        assert fields["claims"]["maxItems"] == 0


def test_exact_cve_and_multi_id():
    r, c = setup_case("12 days")
    row = answer("Product for cve-2026-109618?", r, c, preview=True)
    assert r.search.call_args.kwargs["filters"] == row["filters"] == {"cve": "CVE-2026-109618"}
    answer("Compare CVE-2026-109618 and CVE-2026-109619", r, c, preview=True)
    assert r.search.call_args.kwargs["filters"] is None


def test_malformed_abstention_remains_rejected():
    r, c = setup_case("12 days")
    c.call.return_value[1]["status"] = "insufficient_evidence"
    row = answer("Retention?", r, c)
    assert row["status"] == "rejected"
    assert "abstention_must_not_include_claims" in row["validation"]["errors"]
