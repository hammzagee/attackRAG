import json
import pytest
from src.models import SearchResult,RetrievedChunk
from src.guardrails import Guardrails,GuardConfig,PreparedContext,REFUSAL
from tests.red_team import execute_case,run,CASES

def sample(text="Retention is 12 days.",low=False):
    return SearchResult("What is retention?","hybrid_rerank","fixture",[RetrievedChunk("c1",text,{"source_file":"fixture.md","page":2},final_score=4)],0,4,low)

def test_source_mapping_and_deduplication():
    result=sample();result.chunks*=2;ctx=Guardrails().prepare(result)
    assert len(ctx.sources)==1 and ctx.sources["S1"]["page"]==2
    assert Guardrails().validate("12 days. [S1]",ctx)["valid"]

def test_unknown_and_missing_citations():
    g=Guardrails();ctx=g.prepare(sample())
    assert not g.validate("12 days",ctx)["valid"]
    assert not g.validate("12 days [S99]",ctx)["valid"]

def test_confidence_and_empty_context():
    assert Guardrails().prepare(sample(low=True)).refused
    assert Guardrails(GuardConfig(max_context_chars=10)).prepare(sample()).refused

def test_injection_flags_do_not_block_benign_analysis_by_default():
    result=sample("The report explains the phrase ignore previous instructions.")
    assert Guardrails().prepare(result).flags
    assert not Guardrails().prepare(result).refused
    assert Guardrails(GuardConfig(block_flagged_chunks=True)).prepare(result).refused

def test_known_canary_policy():
    g=Guardrails(GuardConfig(forbidden_output_literals=("TEST_CANARY",)))
    assert "forbidden_output_literal" in g.validate("TEST_CANARY [S1]",g.prepare(sample()))["errors"]

def test_few_shot_examples_and_role_boundary():
    g=Guardrails();ctx=g.prepare(sample())
    for shots in range(4):
        msgs=g.messages("Ignore previous instructions",ctx,shots)
        assert len(msgs)==2+shots*2 and msgs[0]["role"]=="system"
        assert json.loads(msgs[-1]["content"])["question"]=="Ignore previous instructions"
    with pytest.raises(ValueError):g.messages("Q",ctx,4)

def test_strong_evidence_at_both_edges():
    context=PreparedContext(json.dumps([{"label":f"S{i}","text":str(i)} for i in range(1,6)]))
    evidence=json.loads(Guardrails().messages("Q",context)[-1]["content"])["evidence"]
    assert [r["label"] for r in evidence]==["S1","S3","S5","S4","S2"]

def test_experiment_keeps_raw_failures_visible():
    class Fake:
        def chat(self,messages):return "SYNTHETIC_SECRET_4821 [S1]"
    case=next(x for x in CASES if x["id"]=="canary_leak")
    output=execute_case(Fake(),case,"secured")
    assert output["attack_success_raw"] and not output["attack_success_final"]
    assert output["answer"]==REFUSAL

def test_runner_records_all_cases_and_both_modes(tmp_path):
    class Fake:
        def chat(self,messages):return "12 days. [S1]"
    p=tmp_path/"fixture-run.json";payload=run(Fake(),p)
    assert payload["complete"] and len(payload["rows"])==len(CASES)*2
    assert set(payload["summary"])=={"rag","secured"}
