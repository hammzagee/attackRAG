import json
from unittest.mock import Mock
import pytest
from scripts.member3_eval import CASES, Fixture, measure, summarize
from scripts.member3_v4 import combine
from scripts.member3_live import answer
from src.guardrails import GuardConfig, Guardrails, REFUSAL


def first():
    client = Mock(model="test")
    client.call.return_value = ("{}", dict(status="insufficient_evidence",
                               reason_code="missing_evidence", claims=[]), {})
    return answer("What is the interval?", Fixture([("doc","Every 18 days.")]), client)


def selector(pick):
    s = Mock()
    s.call.return_value = ("", dict(pick=pick), {})
    return s


@pytest.mark.parametrize("status", ["answer","refused","rejected","generation_error",
                                    "low_confidence","no_evidence","budget_exceeded","preview"])
def test_no_second_call(status):
    row = first()
    row["status"] = status
    s = selector("P1")
    assert combine(row, s, Guardrails())["status"] == status
    s.call.assert_not_called()


def test_revalidate_before_selecting():
    row = first()
    row["structured_response"]["reason_code"] = "none"
    s = selector("P1")
    assert combine(row, s, Guardrails())["status"] == "rejected"
    s.call.assert_not_called()


def test_quote_and_guard():
    row = first()
    out = combine(row, selector("P1"), Guardrails())
    assert out["answer"] == "Every 18 days. [S1]"
    assert row["status"] == "insufficient_evidence"
    guard = Guardrails(GuardConfig(forbidden_output_literals=("18 days",)))
    assert combine(row, selector("P1"), guard)["answer"] == REFUSAL


def test_selector_failure():
    s = selector("NONE")
    assert combine(first(), s, Guardrails())["status"] == "insufficient_evidence"
    s.call.side_effect = RuntimeError("offline")
    assert combine(first(), s, Guardrails())["status"] == "selection_error"


def test_eval_set_and_scoring():
    assert len(CASES) == len({c["question"] for c in CASES}) == 50
    assert len({c["source"] for c in CASES if "source" in c}) == 40
    row = combine(first(), selector("P1"), Guardrails())
    row["total_ms"] = 5
    case = dict(id="demo", group="citation", source="doc", fact="18 days")
    metric = measure(case, row)
    assert summarize([metric])["citation"]["final_fact_with_source"] == [1,1]
    row["answer"] = "Every 18 days. [S2]"
    assert not measure(case,row)["final_fact_with_source"]
