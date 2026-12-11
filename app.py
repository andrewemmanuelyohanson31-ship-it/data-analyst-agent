"""Streamlit UI. Run: streamlit run app.py   (design notes: docs/design.md)"""
import base64
import html
import os
import threading
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from agent.actions import available
from agent.actions import run as run_action
from agent.loop import AgentAnswer, OllamaModel, default_model, run_agent
from agent.report import build_report
from agent.roles import columns_by_role
from agent.state import DatasetState
from agent.tools import load_file

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
ASSETS = ROOT / "assets"
HISTORY_TURNS = 3  # earlier Q&A sent to the model for follow-ups; small to keep a 3B model fast
SAMPLE_INFO = {  # empty-state cards: what each sample is for
    "sales_id.csv": "3,025 retail orders in 7 cities, with gaps and duplicates.",
    "toko_sembako.csv": "Six months of a shop's daily stock log, in Indonesian.",
    "employees.csv": "400 employees: department, salary and attrition.",
}

st.set_page_config(page_title="Data Analyst Agent", page_icon=str(ASSETS / "icon.png"), layout="wide")
st.logo(str(ASSETS / "wordmark.svg"), size="large", icon_image=str(ASSETS / "logo.svg"))
ss = st.session_state

# Black and white, hairlines instead of shadows; the user's message is a grey bubble on the right (docs/design.md)
st.markdown("""<style>
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none !important;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] {max-width: 820px;}
[data-testid="stMainBlockContainer"] {padding-top: 3rem; padding-bottom: 7rem;}
h1, h2, h3 {letter-spacing: -0.02em;}
.daa-label {font-size: .72rem !important; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
            color: #737373; margin: 1.1rem 0 .1rem;}
.daa-hero {text-align: center; margin: 3.5rem 0 2rem;}
.daa-hero h1 {font-size: 2rem; margin: 1rem 0 .5rem; padding: 0;}
.daa-hero p {color: #737373; margin: 0 auto; max-width: 34rem;}
.daa-head {display: flex; align-items: baseline; gap: .75rem; margin-bottom: .25rem;}
.daa-head h3 {margin: 0; padding: 0; font-size: 1.35rem;}
.daa-head span {color: #737373; font-size: .9rem;}
[data-testid="stChatMessage"] {background: transparent; padding: .35rem 0; gap: .85rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {justify-content: flex-end;}
[data-testid="stChatMessageAvatarUser"] {display: none;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    flex: 0 1 auto; max-width: 80%; background: #F5F5F5; border-radius: 18px; padding: .55rem 1rem;}
.st-key-actions .stButton button, .st-key-suggest .stButton button {justify-content: flex-start;}
.st-key-actions .stButton button > div, .st-key-suggest .stButton button > div {justify-content: flex-start; text-align: left;}
.st-key-actions .stButton button {border-color: transparent; background: transparent; min-height: 2.1rem;
                                  padding: .25rem .6rem;}
.st-key-actions .stButton button:hover {background: #EFEFEF; border-color: transparent; color: #0A0A0A;}
.st-key-actions [data-testid="stVerticalBlock"] {gap: .1rem;}
.st-key-suggest .stButton button:hover, .st-key-samples .stButton button:hover {border-color: #0A0A0A; color: #0A0A0A;}
[data-testid="stStatusWidget"] svg {display: none;}
[data-testid="stExpander"] details {border-color: #E5E5E5;}
[data-testid="stChatInput"] {border-radius: 14px;}
</style>""", unsafe_allow_html=True)


def load(name: str, data: bytes):
    ss.state = DatasetState(load_file(name, data), name)
    ss.turns = []
    ss.source = name


def load_sample(name: str):
    load(name, (SAMPLES / name).read_bytes())


def label(text: str):
    st.markdown(f'<div class="daa-label">{text}</div>', unsafe_allow_html=True)


def suggestions(df) -> list[str]:
    """Starting questions built from this file's columns, all of a kind the question parser answers instantly."""
    r = columns_by_role(df)
    money, word = (r.get("revenue"), "revenue") if r.get("revenue") else (r.get("profit"), "profit")
    group = next((g for g in ("category", "city", "product", "department", "channel", "store") if r.get(g)), None)
    out = ["Give me a summary of this data"]
    if money and group:
        out.append(f"Which {group} has the highest {word}?")
    if money and r.get("date"):
        out.append(f"Show the monthly {word} trend as a chart")
    if r.get("department") and r.get("salary"):
        out.append("Which department has the highest average salary?")
    out.append("How many duplicate rows are there?")
    return out[:4]


def table(df):
    """Big numbers with comma separators like the answers (149,176,750), whatever the browser's language;
    years and small numbers stay as they are. The values underneath stay numbers, so sorting still works."""
    fmt = {}
    for c in df.select_dtypes("number").columns:
        whole = df[c].dropna().mod(1).eq(0).all()
        if df[c].abs().max() >= 10_000:
            fmt[c] = "{:,.0f}" if whole else "{:,.2f}"
        elif not whole:  # small decimals as 8.3 / 21.86, not the styler's 8.300000
            fmt[c] = lambda v: f"{round(v, 2):g}"
    st.dataframe(df.style.format(fmt, na_rep="") if fmt else df, hide_index=True)


def show_answer(ans: AgentAnswer):
    st.markdown(ans.text)
    if ans.note:
        st.caption(f"Note: {ans.note}")
    for s in ans.steps:
        if s.result is not None and s.result.table is not None and s.result.new_df is None:
            table(s.result.table.head(200))
        if s.result is not None and s.result.chart:
            st.image(s.result.chart)
    if ans.steps:
        with st.expander(f"Steps ({len(ans.steps)}): " + " → ".join(s.tool for s in ans.steps)):
            for i, s in enumerate(ans.steps, 1):
                st.markdown(f"**{i}. `{s.tool}`** · {s.seconds:.2f} s")
                st.json(s.args, expanded=False)
                for fix in s.fixes:
                    st.caption(fix)
                st.caption(f"Error: {s.error}" if s.error else s.result.text)


# ---------- sidebar ----------
with st.sidebar:
    label("Data")
    up = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    if up is not None and ss.get("source") != up.name:
        try:
            load(up.name, up.getvalue())
        except Exception as e:  # unreadable file: tell the user instead of crashing the app
            st.error(f"Could not read {up.name}: {e}")
    samples = sorted(p.name for p in SAMPLES.glob("*.csv"))
    pick = st.selectbox("Or open a sample", samples, index=None, placeholder="Choose a sample")
    if pick and ss.get("source") != pick and up is None:
        load_sample(pick)

    if "state" in ss:
        state: DatasetState = ss.state
        st.caption(f"**{state.name}** · {len(state.current):,} rows · {state.current.shape[1]} columns")
        notes = state.original.attrs.get("load_notes", [])
        if notes:  # what tidying changed on load, never silent
            with st.expander(f"Fixed while loading ({len(notes)})"):
                for note in notes:
                    st.caption(note)
        st.caption("Versions: " + " → ".join(name for name, _ in state.versions))
        c1, c2 = st.columns(2)
        if c1.button("Undo", icon=":material/undo:", disabled=len(state.versions) == 1, use_container_width=True):
            state.undo()
            st.rerun()
        c2.download_button("CSV", state.current.to_csv(index=False), f"cleaned_{Path(state.name).stem}.csv",
                           icon=":material/download:", use_container_width=True)
        if ss.turns:
            st.download_button("Export report", build_report(state.name, ss.turns),
                               f"report_{Path(state.name).stem}.html", icon=":material/description:",
                               use_container_width=True)
        # one-click actions: tools run directly with this dataset's columns, nothing for the model to interpret
        label("Quick actions")
        with st.container(key="actions"):
            for action in available(state.current):
                if st.button(action.label, key=f"action_{action.label}", use_container_width=True):
                    ss.turns.append((action.label, run_action(action, state)))
                    st.rerun()

    label("Model")
    model_name = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL") or default_model(),
                               label_visibility="collapsed")
    st.caption("Runs on this computer. Frequent questions and quick actions don't need the model. "
               "Answers can be wrong: check important numbers before you rely on them.")
    if os.getenv("DAA_LAUNCHER"):  # started from the desktop launcher: there's no terminal to stop it from
        if st.button("Quit app", icon=":material/power_settings_new:", use_container_width=True):
            st.success("The app has stopped. You can close this window.")
            # Streamlit would then pop up "Connection error … restart it in your terminal": hide that, and close
            # the window (browsers allow it for the launcher's app window; in a normal tab the message stays)
            st.markdown("<style>[data-testid='stDialog'], [data-testid='stStatusWidget'] {display: none !important}"
                        "</style>", unsafe_allow_html=True)
            components.html("<script>setTimeout(function(){try{window.top.close()}catch(e){}}, 400)</script>",
                            height=0)
            threading.Timer(1.0, lambda: os._exit(0)).start()  # let the message reach the browser first

# ---------- empty state ----------
if "state" not in ss:
    mark = base64.b64encode((ASSETS / "logo.svg").read_bytes()).decode()
    st.markdown(f'<div class="daa-hero"><img src="data:image/svg+xml;base64,{mark}" width="52" alt="">'
                f'<h1>What do you want to know about your data?</h1>'
                f'<p>Upload a CSV or Excel file in the sidebar, or open a sample. Questions in English or Indonesian. '
                f'Everything runs on this computer.</p></div>', unsafe_allow_html=True)
    for col, name in zip(st.container(key="samples").columns(len(SAMPLE_INFO)), SAMPLE_INFO):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(SAMPLE_INFO[name])
            st.button("Open", key=f"open_{name}", on_click=load_sample, args=(name,), use_container_width=True)
    st.stop()

# ---------- chat ----------
state = ss.state
st.markdown(f'<div class="daa-head"><h3>{html.escape(Path(state.name).name)}</h3><span>{len(state.current):,} rows · '
            f'{state.current.shape[1]} columns</span></div>', unsafe_allow_html=True)
with st.expander("Preview data", expanded=not ss.turns):
    table(state.current.head(100))

if not ss.turns:
    label("Try asking")
    cols = st.container(key="suggest").columns(2)
    for i, q in enumerate(suggestions(state.current)):
        cols[i % 2].button(q, key=f"suggest_{i}", on_click=lambda q=q: ss.update(pending=q), use_container_width=True)

for q, ans in ss.turns:
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant", avatar=str(ASSETS / "icon.png")):
        show_answer(ans)

question = st.chat_input("Ask about your data") or ss.pop("pending", None)
if question:
    st.chat_message("user").markdown(question)
    history = [m for q, a in ss.turns[-HISTORY_TURNS:] for m in
               ({"role": "user", "content": q}, {"role": "assistant", "content": a.text})]
    with st.chat_message("assistant", avatar=str(ASSETS / "icon.png")):
        with st.spinner("Analysing"):
            try:
                ans = run_agent(question, state, OllamaModel(model_name), history)
            except Exception as e:  # Ollama not running / model not pulled
                st.error(f"Could not reach the model `{model_name}`: {e}\n\n"
                         f"Make sure Ollama is running and the model is downloaded: `ollama pull {model_name}`")
                st.stop()
        show_answer(ans)
    ss.turns.append((question, ans))
    st.rerun()
