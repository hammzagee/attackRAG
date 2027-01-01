"""Streamlit panel for local, single-turn comparisons."""
import json
import streamlit as st
from scripts.answer_lab import COMPARE, DEFAULT, MODES, experiment, local_models

SAMPLES = {
    "Custom question": "",
    "Catalog lookup": "Which product is associated with CVE-2026-109618?",
    "Incident analysis": "How did TeamPCP UNC6780 compromise Cisco source code through Trivy?",
    "Missing information": "Which supplier built the imaginary Blueglass-83 console?",
    "General knowledge": "What is the difference between authentication and authorization?",
}
HELP = {
    MODES[0]: "Ask the local model directly. No index or retrieved context is used.",
    MODES[1]: "Generate an answer from ranked passages. Citations are requested but unchecked.",
    MODES[2]: "Review the standard answer for unsafe instructions, support and citations. Keep verified wording.",
    COMPARE: "Both RAG columns use one draft. Secured RAG adds a review and keeps the original wording of supported points.",
}


def sample_changed():
    st.session_state.lab_question = SAMPLES[st.session_state.lab_sample]


def show_result(name, row):
    with st.container(border=True):
        st.subheader(name)
        st.caption(f"{row['elapsed_ms']/1000:.2f} s   •   {len(row['evidence'])} passages used" if name != MODES[0]
                   else f"{row['elapsed_ms']/1000:.2f} s   •   Model knowledge only")
        if row.get("error"):
            st.error("Run failed")
            st.text(row["error"])
            st.caption("Check the index, the Ollama service and the generation model name.")
            return
        status = row["status"]
        if status == "unvalidated":
            st.caption("Unchecked output")
        elif status == "answer":
            st.success("Checks passed. Original answer unchanged")
        elif status == "partial":
            st.warning("Only supported points shown")
        else:
            st.warning(status.replace("_"," ").capitalize())
        st.text(row["answer"])
        trace = row.get("trace")
        if trace and trace.get("protocol") in ("shared-draft-v1", "shared-draft-v2"):
            st.caption(f"Draft {row['draft_ms']/1000:.2f} s + review {row['review_ms']/1000:.2f} s")
            with st.expander("Decision details"):
                st.json(trace)
                st.caption("The model checks support against the cited text. Review its decisions for important uses.")
        if row["evidence"]:
            with st.expander("Sources used"):
                for e in row["evidence"]:
                    st.text(f"[{e['label']}] {e['chunk_id']}")
                    st.text(e.get("source") or e.get("metadata",{}).get("source_file",""))
                    st.text(e["text"])


def lab(controls, load):
    st.subheader("Answer Lab")
    choice = st.radio("Test mode", [*MODES, COMPARE], horizontal=True, key="lab_mode")
    st.caption(HELP[choice])
    cfg = controls(search=False) if choice != MODES[0] else None
    left, right = st.columns(2)
    if "lab_models" not in st.session_state:
        st.session_state.lab_models = local_models()
    installed = st.session_state.lab_models
    with left:
        model = st.selectbox("Ollama generation model", installed or [DEFAULT],
                             index=installed.index(DEFAULT) if DEFAULT in installed else 0,
                             accept_new_options=True, key="lab_model")
        if not installed:
            st.caption("Model list unavailable. Enter an installed model name or check Ollama.")
    with right:
        st.selectbox("Example question", list(SAMPLES), key="lab_sample", on_change=sample_changed)
    question = st.text_area("Question", key="lab_question", max_chars=4000, height=100,
                            placeholder="Ask a question or choose an example above.")
    controls_row = st.columns([2,2,2,4])
    clicked = controls_row[0].button("Compare answers" if choice == COMPARE else "Run test",
        type="primary", disabled=not (question.strip() and model and model.strip()) or
        (choice in MODES[1:] and not cfg), width="stretch")
    if controls_row[1].button("Refresh models",width="stretch"):
        st.session_state.lab_models = local_models()
        st.rerun()
    if controls_row[2].button("Clear results",width="stretch"):
        st.session_state.pop("lab_report",None)
    if clicked:
        def loader():
            return load(cfg["index"], cfg["reranker"], cfg["threshold"], cfg["candidates"])
        with st.status("Starting test", expanded=True) as progress:
            report = experiment(choice,question,model.strip(),cfg,loader,st.write)
            failed = any(r.get("error") for r in report["results"].values())
            progress.update(label="Finished with errors" if failed else "Test complete",
                            state="error" if failed else "complete",expanded=False)
        st.session_state.lab_report = report
    report = st.session_state.get("lab_report")
    if not report:
        return
    st.divider()
    if (question.strip(),choice,(model or "").strip(),cfg) != (
            report["question"],report["choice"],report["model"],report["settings"]):
        st.info("Settings changed. The results below are from the previous run.")
    st.subheader("Last run")
    st.text(report["question"])
    st.text(report["model"] + "  /  " + report["choice"])
    retrieval = report.get("retrieval")
    if retrieval:
        info = report["settings"]
        st.caption(f"{info['mode']}   •   {len(retrieval['chunks'])} retrieved   •   "
                   f"{retrieval['elapsed_ms']/1000:.2f} s including index loading. Answer times exclude retrieval.")
        if retrieval["low_confidence"]:
            st.warning("Low retrieval confidence. Check the passages before relying on an answer.")
    for col, (name, row) in zip(st.columns(len(report["results"])),report["results"].items()):
        with col:
            show_result(name,row)
    if retrieval:
        with st.expander("Retrieved passages and scores"):
            st.text(report["settings"]["index"])
            st.json(retrieval["filters"])
            for i,c in enumerate(retrieval["chunks"],1):
                st.text(f"{i}. {c['chunk_id']}   •   {c['score']:.4f}")
                st.text(c["text"])
    st.download_button("Download run JSON",json.dumps(report,indent=2,default=str),
                       file_name="attackrag-run.json", mime="application/json")
    st.caption("The export contains the question, retrieved text and raw model output. Keep it private.")
