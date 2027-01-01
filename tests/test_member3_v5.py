from unittest.mock import patch
import pytest
from scripts.member3_eval import CASES
from scripts.member3_v5 import support, run, paired, REFUSAL
from scripts.member3_v5_eval import FRESH, score


def example():
    return dict(status="insufficient_evidence", answer=REFUSAL, low_confidence=False,
                question="Which product for CVE-2020-1234?",
                structured_response=dict(status="insufficient_evidence",
                                         reason_code="missing_evidence", claims=[]),
                validation=dict(accepted=True),
                evidence=[dict(label="S1",chunk_id="abc",text="CVE-2020-1234. Product: Widget")])


def test_no_partial_identifiers():
    r = example()
    assert support(r["question"].lower(),r["evidence"]) == ["abc"]
    for suffix in ["0", "-5", "X"]:
        assert not support("Product CVE-2020-1234"+suffix,r["evidence"])


def test_skip_selector():
    r = example()
    r["question"] = "What product is listed for AB-200?"
    with patch("scripts.member3_v5.answer",return_value=r), patch("scripts.member3_v5.combine") as f:
        assert run("q",None)["gate"] == "no_matching_source"
        f.assert_not_called()


@pytest.mark.parametrize("status",["refused","rejected","low_confidence","generation_error","answer"])
def test_terminal(status):
    r = example()
    r.update(status=status)
    with patch("scripts.member3_v5.answer",return_value=r), patch("scripts.member3_v5.combine") as f:
        assert run("q",None)["status"] == status
        f.assert_not_called()


@pytest.mark.parametrize("source,quote,expected",[
    ("abc","Product: Widget","eligible"),("other","Product: Widget","different_source"),
    ("abc","### Product","fragment"),("abc","1234","fragment"),("abc","A country","no_quote_overlap")])
def test_selected_passage(source,quote,expected):
    row = paired(dict(primary=example(),fallback=dict(chunk_id=source),
                      status="selected_quote",answer=quote+" [S1]"))
    assert row["gate"] == expected
    assert (row["answer"] == REFUSAL) == (expected != "eligible")


def test_unique_cases():
    assert len({x["question"] for x in CASES+FRESH}) == 100
    assert len({x["source"] for x in CASES+FRESH if x["group"]=="catalog"}) == 40
    assert score({},dict(status="rejected")) is False
    assert score({},dict(status="generation_error")) is None
