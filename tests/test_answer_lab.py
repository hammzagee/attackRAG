import json
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.answer_lab import COMPARE, MODES, PlainClient, experiment, retrieve
from scripts.member3_eval import Fixture

CFG = dict(filters={},mode="bm25",top_k=5)
Q = "What is the audit interval for Falcon?"


def test_direct_never_loads_index():
    loader = Mock()
    with patch("scripts.answer_lab.PlainClient.call",return_value=("ok",None,{})) as call:
        data = experiment(MODES[0],Q,"model",None,loader)
    loader.assert_not_called()
    call.assert_called_once_with(Q,[])
    assert PlainClient().build_request(Q,[])["messages"] == [{"role":"user","content":Q}]
    assert data["results"][MODES[0]]["answer"] == "ok"


def test_no_passages_no_standard_generation():
    with patch("scripts.answer_lab.PlainClient.call") as call:
        data = experiment(MODES[1],Q,"model",CFG,lambda: Fixture([]))
    call.assert_not_called()
    assert data["results"][MODES[1]]["status"] == "no_evidence"


def test_no_index_keeps_direct_result():
    with patch("scripts.answer_lab.PlainClient.call",return_value=("ok",None,{})):
        data = experiment(COMPARE,Q,"model",None,Mock())
    assert [r["status"] for r in data["results"].values()] == ["unvalidated","error","error"]


def test_explicit_filter_wins():
    engine = Mock(wraps=Fixture([]))
    cfg = dict(CFG,filters={"cve":"CVE-2020-1234","format":"yaml"})
    retrieve(engine,"Which product for CVE-2021-2222?",cfg)
    engine.search.assert_called_once()
    assert engine.search.call_args.kwargs["filters"] == cfg["filters"]


def test_lab_ui(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    path = Path(__file__).resolve().parents[1]/"scripts"/"explorer_ui.py"
    monkeypatch.chdir(tmp_path)
    folder = tmp_path/"indexes"/"fixture"
    folder.mkdir(parents=True)
    (folder/"manifest.json").write_text(json.dumps(dict(embedding_model="mock",index_type="flat",
                                                     num_chunks=1,embedding_dim=3)))
    st.cache_resource.clear()
    engine = Mock(wraps=Fixture([("report","The Falcon audit interval is weekly.")]))
    draft = "The Falcon audit interval is weekly. [S1]"
    with patch("scripts.answer_lab_ui.local_models",return_value=["demo"]), \
         patch("src.retriever.AttackRAGRetriever",return_value=engine), \
         patch("scripts.answer_lab.PlainClient.call",return_value=(draft,None,{})) as generate, \
         patch("scripts.draft_review.Reviewer.call",return_value=("",{"L1":"SUPPORTED"},{})):
        app = AppTest.from_file(str(path),default_timeout=45).run()
        assert not app.exception
        app.text_area(key="lab_question").set_value(Q)
        app.radio(key="lab_mode").set_value(COMPARE).run()
        assert not app.exception
        app.button[0].click().run()
        assert not app.exception
        results = app.session_state["lab_report"]["results"]
        assert list(results) == list(MODES)
        assert results[MODES[2]]["status"] == "answer",results
        assert results[MODES[1]]["answer"] == results[MODES[2]]["answer"] == draft
        assert generate.call_count == 2
        assert results[MODES[1]]["evidence"][0]["chunk_id"] == "report"
        engine.search.assert_called_once()
        for mode in MODES:
            app.radio(key="lab_mode").set_value(mode).run()
            app.button[0].click().run()
            assert not app.exception
            assert list(app.session_state["lab_report"]["results"]) == [mode]
        for page in ("Search & Inspect","Process Chunks & Build Index","Benchmarks"):
            app.radio[0].set_value(page).run()
            assert not app.exception
    st.cache_resource.clear()
