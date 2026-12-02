"""ReconAI analyst workspace."""
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from reconai.agent import build_agent
from reconai.policies import PolicyIndex
from reconai.service import export_csv, read_csv, run
from reconai.storage import save_snapshot
from reconai.synthetic import generate

ARTIFACTS = Path(__file__).resolve().parent / "artifacts" / "runs"

st.set_page_config(page_title="ReconAI", page_icon="📊", layout="wide")
st.title("ReconAI")
st.caption("Enterprise financial reconciliation · Transaction review and policy investigation")

with st.sidebar:
    st.header("Data sources")
    demo = st.button("Run synthetic demo", use_container_width=True)
    bank_file = st.file_uploader("Bank statement", type="csv")
    ledger_file = st.file_uploader("General ledger", type="csv")
    upload = st.button("Reconcile uploads", disabled=not (bank_file and ledger_file),
                       use_container_width=True)
    model = st.text_input("Local Ollama model (optional)", value=os.getenv("RECONAI_OLLAMA_MODEL", ""))
    semantic = st.checkbox("Use local semantic policy search")
    st.caption("CSV fields: id, date, amount, currency, description, reference. Limit: 2 MiB and 5,000 rows per source.")

if demo or upload:
    try:
        with st.spinner("Reconciling transactions…"):
            if demo:
                bank, ledger, _ = generate()
            else:
                bank, ledger = (read_csv(file.getvalue()) for file in (bank_file, ledger_file))
            matches, issues = run(bank, ledger)
            ARTIFACTS.mkdir(parents=True, exist_ok=True)
            path = ARTIFACTS / (uuid4().hex + ".sqlite3")
            save_snapshot(path, matches, issues)
            st.session_state["run"] = (path, matches, issues, bank, ledger)
            st.session_state["history"] = []
    except ValueError as error:
        st.error(str(error))

if "run" not in st.session_state:
    st.info("Run the synthetic demo or upload a bank statement and general ledger to begin.")
    st.stop()

path, matches, issues, bank, ledger = st.session_state["run"]
for col, (label, value) in zip(st.columns(4), (
    ("Bank rows", len(bank)), ("Ledger rows", len(ledger)), ("Matched pairs", len(matches)),
    ("Rows flagged for review", len(issues[["source", "id"]].drop_duplicates())),
)):
    col.metric(label, value)

overview, transactions, assistant = st.tabs(["Overview", "Transactions", "Investigation"])
with overview:
    left, right = st.columns(2)
    for column, title, frame, key in (
        (left, "Matching methods", matches, "method"), (right, "Review flags", issues, "kind"),
    ):
        with column:
            st.subheader(title)
            if frame.empty:
                st.caption("No records")
            else:
                st.bar_chart(frame[key].value_counts().rename("Count"))

with transactions:
    st.caption("Match variances and review amounts use signed minor units.")
    for label, frame in (("Matches", matches), ("Review flags", issues)):
        st.subheader(label)
        current = frame
        if label == "Review flags":
            filters = st.multiselect("Issue type", sorted(frame.kind.unique()))
            if filters:
                current = frame[frame.kind.isin(filters)]
        st.dataframe(current, hide_index=True, use_container_width=True)
        st.download_button(f"Download {label.lower()}", export_csv(current),
                           label.lower().replace(" ", "_") + ".csv", "text/csv")
    with st.expander("Source transactions"):
        source = st.segmented_control("Source", ["Bank", "Ledger"], default="Bank")
        frame = ledger if source == "Ledger" else bank
        st.dataframe(frame, hide_index=True, use_container_width=True)


@st.cache_resource
def policy_index(semantic_search):
    return PolicyIndex(semantic=semantic_search)


def show(result):
    st.text(result["answer"])
    st.caption(f"Planner: {result['mode']}")
    for item in result.get("results", []):
        if item["tool"] == "query_results":
            data = item["data"]
            st.dataframe(pd.DataFrame(data["rows"], columns=data["columns"]), hide_index=True)


with assistant:
    st.caption("Try ‘How many duplicates?’ or ‘What is the policy for reviewing amount discrepancies?’")
    history = st.session_state["history"]
    for question, result in history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            show(result)
    if question := st.chat_input("Ask about this run or a financial policy"):
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            with st.spinner("Investigating…"):
                try:
                    index = policy_index(semantic)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    st.warning(f"Semantic index unavailable. Using local keyword retrieval. {error}")
                    index = policy_index(False)
                result = build_agent(path, index, model.strip() or None).invoke({"question": question})
                show(result)
                history.append((question, result))
