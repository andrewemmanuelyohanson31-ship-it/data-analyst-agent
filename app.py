"""Streamlit UI. Run: streamlit run app.py"""
import os
import threading
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from agent.actions import available
from agent.actions import run as run_action
from agent.loop import AgentAnswer, OllamaModel, default_model, run_agent
from agent.report import build_report
from agent.state import DatasetState
from agent.tools import load_file

SAMPLES = Path(__file__).parent / "samples"
HISTORY_TURNS = 3  # earlier Q&A sent to the model for follow-ups; small to keep a 3B model fast

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")
ss = st.session_state


def load(name: str, data: bytes):
    ss.state = DatasetState(load_file(name, data), name)
    ss.turns = []
    ss.source = name


def show_answer(ans: AgentAnswer):
    st.markdown(ans.text)
    if ans.note:
        st.caption(f"⚠️ {ans.note}")
    for s in ans.steps:
        if s.result is not None and s.result.table is not None and s.result.new_df is None:
            st.dataframe(s.result.table.head(200), hide_index=True)
        if s.result is not None and s.result.chart:
            st.image(s.result.chart)
    if ans.steps:
        with st.expander(f"Steps ({len(ans.steps)}): " + " → ".join(s.tool for s in ans.steps)):
            for i, s in enumerate(ans.steps, 1):
                st.markdown(f"**{i}. `{s.tool}`** · {s.seconds:.2f}s")
                st.json(s.args, expanded=False)
                for fix in s.fixes:
                    st.caption(f"🔧 {fix}")
                st.caption(f"Error: {s.error}" if s.error else s.result.text)


# ---------- sidebar ----------
with st.sidebar:
    st.header("📊 Data Analyst Agent")
    up = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if up is not None and ss.get("source") != up.name:
        try:
            load(up.name, up.getvalue())
        except Exception as e:  # unreadable file: tell the user instead of crashing the app
            st.error(f"Could not read {up.name}: {e}")
    samples = sorted(p.name for p in SAMPLES.glob("*.csv"))
    pick = st.selectbox("…or try a sample", ["—"] + samples)
    if pick != "—" and ss.get("source") != pick and up is None:
        load(pick, (SAMPLES / pick).read_bytes())

    if "state" in ss:
        state: DatasetState = ss.state
        st.caption(f"**{state.name}** · {len(state.current):,} rows × {state.current.shape[1]} columns")
        for note in state.original.attrs.get("load_notes", []):  # what tidying changed on load, never silent
            st.caption(f"🧽 {note}")
        st.caption("Versions: " + " → ".join(label for label, _ in state.versions))
        c1, c2 = st.columns(2)
        if c1.button("Undo", disabled=len(state.versions) == 1, use_container_width=True):
            state.undo()
            st.rerun()
        c2.download_button("CSV", state.current.to_csv(index=False), f"cleaned_{Path(state.name).stem}.csv",
                           use_container_width=True)
        if ss.turns:
            st.download_button("Export report (HTML)", build_report(state.name, ss.turns),
                               f"report_{Path(state.name).stem}.html", use_container_width=True)
    if "state" in ss:
        # one-click actions: tools run directly with this dataset's columns, nothing for the model to interpret
        st.subheader("Quick actions")
        for action in available(ss.state.current):
            if st.button(action.label, key=f"action_{action.label}", use_container_width=True):
                ss.turns.append((action.label, run_action(action, ss.state)))
                st.rerun()
    model_name = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL") or default_model())
    if os.getenv("DAA_LAUNCHER"):  # started from the desktop launcher: there's no terminal to stop it from
        if st.button("⏻ Quit app", use_container_width=True):
            st.success("The app has stopped. You can close this window.")
            # Streamlit would then pop up "Connection error … restart it in your terminal": hide that, and close
            # the window (browsers allow it for the launcher's app window; in a normal tab the message stays)
            st.markdown("<style>[data-testid='stDialog'], [data-testid='stStatusWidget'] {display: none !important}"
                        "</style>", unsafe_allow_html=True)
            components.html("<script>setTimeout(function(){try{window.top.close()}catch(e){}}, 400)</script>",
                            height=0)
            threading.Timer(1.0, lambda: os._exit(0)).start()  # let the message reach the browser first

# ---------- chat ----------
if "state" not in ss:
    st.info("Upload a CSV/Excel file or pick a sample dataset in the sidebar to start.")
    st.markdown("Try: *“which city had the highest revenue?”*, *“clean the missing values”*, "
                "*“show monthly revenue trend”*, *“kota mana dengan penjualan tertinggi?”*")
    st.markdown("For a shop (sample **toko_sembako.csv**): *“produk apa yang harus segera di-restock?”*, "
                "*“hari apa penjualan paling sepi?”*, *“produk mana yang paling jarang terjual?”*")
    st.stop()

with st.expander("Preview data", expanded=not ss.turns):
    st.dataframe(ss.state.current.head(100), hide_index=True)

for q, ans in ss.turns:
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant"):
        show_answer(ans)

if question := st.chat_input("Ask about your data…"):
    st.chat_message("user").markdown(question)
    history = [m for q, a in ss.turns[-HISTORY_TURNS:] for m in
               ({"role": "user", "content": q}, {"role": "assistant", "content": a.text})]
    with st.chat_message("assistant"):
        with st.spinner("Analysing…"):
            try:
                ans = run_agent(question, ss.state, OllamaModel(model_name), history)
            except Exception as e:  # Ollama not running / model not pulled
                st.error(f"Could not reach the model `{model_name}`: {e}\n\n"
                         f"Make sure Ollama is running and the model is downloaded: `ollama pull {model_name}`")
                st.stop()
        show_answer(ans)
    ss.turns.append((question, ans))
    st.rerun()
