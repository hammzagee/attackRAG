import json
from unittest.mock import Mock
import pytest
from scripts.member3_replay import replay, Selector


def fixture(pick):
    payload = dict(question="Which product?", evidence=[
        dict(label="S2", text="Record\nProduct: Example\n  Suite", chunk_id="x")])
    row = dict(**payload, protocol="live-v2", low_confidence=False,
               status="insufficient_evidence", validation={"accepted": True},
               messages=[{"content": json.dumps(payload)}])
    client = Mock(model="fixture")
    client.call.return_value = ("", pick, {})
    return row, client


def test_bound_quote():
    row, client = fixture({"pick": "P2"})
    body = Selector().build_request(row["question"], row["evidence"])
    assert body["format"]["properties"]["pick"]["enum"] == ["P1", "P2", "NONE"]
    assert replay(row, client)["answer"] == "Product: Example Suite [S2]"


@pytest.mark.parametrize("reply,status", [
    ({"pick":"NONE"}, "insufficient_evidence"), ({"pick":"P8"}, "rejected"),
    ({"pick":"P1", "text":"extra"}, "rejected"), (None, "rejected")])
def test_selection_checks(reply, status):
    assert replay(*fixture(reply))["status"] == status


def test_preserve_gate():
    row, client = fixture({"pick":"P1"})
    row["low_confidence"] = True
    with pytest.raises(ValueError):
        replay(row, client)
    row["low_confidence"] = False
    row["question"] = "Changed"
    with pytest.raises(ValueError):
        replay(row, client)
    client.call.assert_not_called()


def test_flagged():
    row, client = fixture({"pick":"P1"})
    row["flags"] = [dict(chunk_id="x", reason="instruction-like content")]
    assert replay(row, client)["status"] == "flagged_source"
