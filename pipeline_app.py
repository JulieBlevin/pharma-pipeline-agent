"""
===============================================================================
 PIPELINE INTELLIGENCE AGENT: WEB INTERFACE
 (a browser front end for pipeline_agent.py, built with Streamlit)
===============================================================================

WHAT IT IS
----------
A local web page for pharma professionals (competitive-intelligence analysts,
medical affairs, market access) to run the Pipeline Intelligence Agent and read
its results. It does NOT change how the agent works: it imports the six agent
steps from pipeline_agent.py and runs them in the same order, so the CLI
(`python pipeline_agent.py --demo`) keeps working exactly as before.

WHAT THE PAGE SHOWS
-------------------
    Inputs           disease, our product, our mechanism (left sidebar)
    Live progress    a six-step tracker and the agent's console, line by line
    Results          headline numbers, executive summary, threat table with
                     the P + T + M + S score breakdown, competitor dossiers
                     (FACT vs INFERENCE side by side), every trial cited with a
                     link to ClinicalTrials.gov, Ireland footprint, the agent's
                     decision log, and the safeguards that fired.
    Saved runs       every run is saved (reports/*.json), so a finished run can
                     be reopened from the sidebar without calling Gemma again.

HOW TO RUN (on a Mac, inside the project folder)
------------------------------------------------
    .venv/bin/python pipeline_app.py

This opens the page in your web browser (http://localhost:8501). The API key is
read from the same ".env" file as the CLI:  GEMINI_API_KEY=YOUR_API_KEY_HERE

Requirements: pip install streamlit google-genai python-dotenv httpx
===============================================================================
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import streamlit as st

import pipeline_agent as pa   # the agent itself (same folder)

APP_DIR = Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# 0. ONE-COMMAND LAUNCH
#    `python pipeline_app.py` restarts itself under Streamlit with the
#    professional colour theme, and opens the browser.
# -----------------------------------------------------------------------------

THEME = {
    "primaryColor": "#0E5E8A",              # deep pharma blue (buttons, focus)
    "backgroundColor": "#FFFFFF",
    "secondaryBackgroundColor": "#F2F5F8",  # sidebar and panels
    "textColor": "#1B2733",
}

if __name__ == "__main__" and not st.runtime.exists():
    import threading
    import webbrowser
    from streamlit.web import cli as stcli

    threading.Timer(2.5, lambda: webbrowser.open("http://localhost:8501")).start()
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()),
                "--server.headless=true",              # no e-mail prompt in the Terminal
                "--browser.gatherUsageStats=false",
                "--client.toolbarMode=minimal",          # hides the "Deploy" button
                "--theme.base=light"] + [f"--theme.{k}={v}" for k, v in THEME.items()]
    sys.exit(stcli.main())


# =============================================================================
# 1. PAGE SET-UP AND STYLE
# =============================================================================

st.set_page_config(page_title="Pipeline Intelligence Agent", page_icon="💊",
                   layout="wide", initial_sidebar_state="expanded")

NAVY, BLUE, TEAL = "#0B2E4F", "#0E5E8A", "#0E7C86"
THREAT_STYLE = {   # text colour, background colour
    "High": ("#9F1D14", "#FDE7E5"),
    "Medium": ("#92400E", "#FEF3C7"),
    "Low": ("#166534", "#DCFCE7"),
}
STEPS = [("PLAN", "Gemma designs the search strategy"),
         ("SEARCH", "Live query of ClinicalTrials.gov"),
         ("EXTRACT", "Gemma names each drug and mechanism"),
         ("DECIDE", "Gemma reviews gaps, chooses next search"),
         ("ASSESS", "Threat score out of 100"),
         ("REPORT", "Briefing with verified citations")]

st.markdown(f"""
<style>
  .block-container {{padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1500px;}}
  h1, h2, h3, h4 {{color: {NAVY}; letter-spacing: -0.01em;}}
  .app-header {{background: linear-gradient(90deg, {NAVY} 0%, {BLUE} 100%); color: #fff;
      padding: 18px 26px; border-radius: 10px; margin-bottom: 14px;}}
  .app-header h1 {{color: #fff; font-size: 1.65rem; margin: 0; padding: 0;}}
  .app-header p {{color: #D6E4F0; margin: 4px 0 0 0; font-size: 0.95rem;}}
  .app-header .tag {{float: right; background: rgba(255,255,255,0.14); color: #fff;
      border: 1px solid rgba(255,255,255,0.35); padding: 3px 10px; border-radius: 99px;
      font-size: 0.75rem; margin-top: 4px;}}
  .context-strip {{display: flex; flex-wrap: wrap; gap: 0; border: 1px solid #D9E1E8;
      border-radius: 8px; overflow: hidden; margin-bottom: 14px; background: #fff;}}
  .context-strip div {{flex: 1 1 150px; padding: 9px 14px; border-right: 1px solid #E5EAF0;}}
  .context-strip div:last-child {{border-right: none;}}
  .context-strip small {{display: block; color: #5B6B7B; font-size: 0.7rem;
      text-transform: uppercase; letter-spacing: 0.06em;}}
  .context-strip b {{color: {NAVY}; font-size: 0.92rem;}}
  .kpi {{background: #fff; border: 1px solid #D9E1E8; border-radius: 8px; padding: 12px 14px;
      border-top: 3px solid {BLUE}; min-height: 112px;}}
  .kpi .label {{color: #5B6B7B; font-size: 0.72rem; text-transform: uppercase;
      letter-spacing: 0.06em;}}
  .kpi .value {{color: {NAVY}; font-size: 1.7rem; font-weight: 700; line-height: 1.2;}}
  .kpi .sub {{color: #5B6B7B; font-size: 0.78rem;}}
  .badge {{display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 1px 7px;
      border-radius: 4px; letter-spacing: 0.05em; vertical-align: middle;}}
  .fact {{background: #E0F0F1; color: #0B5C63; border: 1px solid #A9D3D6;}}
  .inference {{background: #EFE9FB; color: #5B3BA8; border: 1px solid #CDBDF0;}}
  .threat {{display: inline-block; font-weight: 700; padding: 1px 9px; border-radius: 99px;
      font-size: 0.8rem;}}
  .stepper {{display: flex; gap: 8px; margin: 4px 0 12px 0;}}
  .step {{flex: 1; border: 1px solid #D9E1E8; border-radius: 8px; padding: 9px 11px;
      background: #fff; min-height: 78px;}}
  .step .n {{font-size: 0.68rem; color: #5B6B7B; letter-spacing: 0.06em;}}
  .step .t {{font-weight: 700; color: {NAVY}; font-size: 0.9rem;}}
  .step .d {{font-size: 0.74rem; color: #5B6B7B; line-height: 1.25;}}
  .step.active {{border: 2px solid {BLUE}; background: #EEF5FB;}}
  .step.done {{border-color: #A9D3D6; background: #F1F8F8;}}
  .step.done .n {{color: {TEAL};}}
  .console {{background: #0F1B26; color: #D5DEE6; font-family: Menlo, Consolas, monospace;
      font-size: 0.76rem; line-height: 1.45; border-radius: 8px; padding: 12px 14px;
      max-height: 460px; overflow-y: auto; white-space: pre-wrap;}}
  .console .banner {{color: #7CC4E8; font-weight: 700;}}
  .console .warn {{color: #F6C177;}}
  .console .guard {{color: #C4A7FF;}}
  .console .head {{color: #9FE0C9; font-weight: 700;}}
  .card {{background: #fff; border: 1px solid #D9E1E8; border-radius: 8px; padding: 14px 16px;
      height: 100%;}}
  .card h4 {{margin: 0 0 6px 0; font-size: 1rem;}}
  .muted {{color: #5B6B7B; font-size: 0.85rem;}}
  .timeline {{border-left: 3px solid {BLUE}; margin-left: 6px; padding-left: 16px;}}
  .timeline .item {{margin-bottom: 12px;}}
  .timeline .item b {{color: {NAVY};}}
  .disclaimer {{color: #5B6B7B; font-size: 0.78rem; border-top: 1px solid #E5EAF0;
      margin-top: 28px; padding-top: 10px;}}
  div[data-testid="stTabs"] button p {{font-size: 0.92rem; font-weight: 600;}}
</style>
""", unsafe_allow_html=True)


def badge(kind: str) -> str:
    """Small FACT / INFERENCE label used everywhere on the page."""
    return f'<span class="badge {kind.lower()}">{kind.upper()}</span>'


def threat_pill(level: str) -> str:
    fg, bg = THREAT_STYLE.get(level, ("#333", "#eee"))
    return f'<span class="threat" style="color:{fg};background:{bg}">{level}</span>'


def esc(text) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def kv_table(rows) -> str:
    """A clean two-column label/value table (used in the competitor dossier)."""
    body = "".join(f'<tr><td style="color:#5B6B7B;width:45%">{esc(k)}</td>'
                   f'<td style="color:{NAVY};font-weight:600">{esc(v)}</td></tr>' for k, v in rows)
    return f'<table style="width:100%;font-size:0.9rem">{body}</table>'


def kpi(label: str, value, sub: str = "", colour: str = BLUE) -> str:
    return (f'<div class="kpi" style="border-top-color:{colour}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


st.markdown("""
<div class="app-header">
  <span class="tag">For qualified pharma professionals</span>
  <h1>Pipeline Intelligence Agent</h1>
  <p>Competitive pipeline screening from live ClinicalTrials.gov data, reasoned by Gemma,
     with every claim labelled FACT or INFERENCE and every trial ID verified in code.</p>
</div>""", unsafe_allow_html=True)


# =============================================================================
# 2. LIVE PROGRESS: turns the agent's console output into the step tracker
#    and a colour-coded console on the page (it still prints in the Terminal).
# =============================================================================

class LiveConsole(io.TextIOBase):
    """Receives everything the agent prints and updates the page as it happens."""

    def __init__(self, stepper_box, status_box, console_box, terminal):
        self.stepper_box, self.status_box, self.console_box = stepper_box, status_box, console_box
        self.terminal = terminal            # the real Terminal, so the CLI view stays
        self.lines: list[str] = []
        self.buffer = ""
        self.current = None                 # index of the step running now
        self.visits = [0] * len(STEPS)      # how often each step ran (the loop repeats 2-4)
        self.started = time.time()
        self.render_stepper()

    def write(self, text: str) -> int:
        self.terminal.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.handle(line)
        return len(text)

    def flush(self) -> None:
        self.terminal.flush()

    def handle(self, line: str) -> None:
        if set(line.strip()) <= {"=", "#"}:
            return                          # skip the ===== and ##### rule lines
        self.lines.append(line)
        match = re.match(r"\s*STEP (\d): (\w+)", line)
        if match:
            self.current = int(match.group(1)) - 1
            self.visits[self.current] += 1
            self.render_stepper()
        elif line.strip().startswith("DONE"):
            self.current = len(STEPS)
            self.render_stepper()
        if line.strip():
            elapsed = int(time.time() - self.started)
            self.status_box.markdown(
                f'<div class="muted">⏱ {elapsed // 60}m {elapsed % 60:02d}s &nbsp;·&nbsp; '
                f'latest: {esc(line.strip()[:160])}</div>', unsafe_allow_html=True)
        self.console_box.markdown(console_html(self.lines[-250:], live=True),
                                  unsafe_allow_html=True)

    def render_stepper(self) -> None:
        self.stepper_box.markdown(stepper_html(self.current, self.visits), unsafe_allow_html=True)


def stepper_html(current, visits) -> str:
    cells = []
    for i, (name, desc) in enumerate(STEPS):
        if current is not None and (i < current or current >= len(STEPS) or
                                    (visits[i] and i != current)):
            css, mark = "done", "✓ "
        elif i == current:
            css, mark = "active", "● "
        else:
            css, mark = "", ""
        runs = f" · ×{visits[i]}" if visits[i] > 1 else ""
        cells.append(f'<div class="step {css}"><div class="n">{mark}STEP {i + 1}{runs}</div>'
                     f'<div class="t">{name}</div><div class="d">{desc}</div></div>')
    return '<div class="stepper">' + "".join(cells) + "</div>"


def console_html(lines: list[str], live: bool = False) -> str:
    out = []
    for line in lines:
        text = esc(line)
        if re.match(r"\s*(STEP \d|DONE):", line):
            text = f'<span class="banner">{text}</span>'
        elif "WARNING" in line:
            text = f'<span class="warn">{text}</span>'
        elif "[GUARD]" in line:
            text = f'<span class="guard">{text}</span>'
        elif line.startswith("#"):
            text = f'<span class="head">{text}</span>'
        out.append(text)
    # When live, the newest line is shown first so it is always visible.
    body = "\n".join(reversed(out) if live else out)
    return f'<div class="console">{body}</div>'


# =============================================================================
# 3. RUNNING THE AGENT
#    The same steps, in the same order, as run_agent() in pipeline_agent.py.
#    The difference: the results are kept as data for the page, not only
#    written to a markdown file.
# =============================================================================

def make_llm(test_mode: bool):
    """Return the real Gemma client, or the fake one in test mode."""
    if test_mode:
        return pa.MockGemma()
    try:
        from dotenv import load_dotenv
        load_dotenv(APP_DIR / ".env")
    except ImportError:
        pass
    api_key = os.getenv(pa.API_KEY_ENV_NAME)
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        raise RuntimeError(f"No API key found. Create a .env file in {APP_DIR} containing "
                           f"{pa.API_KEY_ENV_NAME}=YOUR_API_KEY_HERE (with your real key).")
    return pa.GemmaClient(api_key)


def run_agent_for_ui(llm, disease: str, our_product: str, our_mechanism: str,
                     console: LiveConsole) -> dict | None:
    state = pa.AgentState(disease=disease.strip(), our_product=our_product.strip(),
                          our_mechanism=our_mechanism.strip())
    print("#" * 78)
    print(f"#  PIPELINE INTELLIGENCE AGENT  |  disease: {state.disease}")
    if state.our_mechanism:
        print(f"#  our product: {state.our_product or '(unnamed)'}  |  mechanism: {state.our_mechanism}")
    print("#" * 78)

    pa.step1_plan(llm, state)
    first_searches = [("condition", t) for t in state.plan["condition_terms"][:2]]
    new_trials = pa.step2_search(state, first_searches)
    pa.step3_extract(llm, state, new_trials)

    for round_number in range(1, pa.MAX_FOLLOW_UP_ROUNDS + 1):   # GUARD 8: capped loop
        next_searches = pa.step4_decide(llm, state, round_number)
        if not next_searches:
            break
        new_trials = pa.step2_search(state, next_searches)
        if not new_trials:
            pa.info("This round found no new trials, so the agent stops searching.")
            state.decision_log.append(f"Round {round_number}: no new trials found; loop ended.")
            break
        pa.step3_extract(llm, state, new_trials)
    else:
        state.decision_log.append("Search loop reached its maximum number of rounds.")

    if not state.trials:
        pa.warn("No active Phase 2/3 drug trials were found. Check the spelling of the "
                "disease or try a broader term.")
        return None

    competitors = pa.step5_assess(llm, state)

    # Keep a copy of the executive summary that step 6 writes, for the page.
    captured = {}
    original_summary = pa._write_summary

    def capture_summary(*args, **kwargs):
        captured["summary"] = original_summary(*args, **kwargs)
        return captured["summary"]

    pa._write_summary = capture_summary
    try:
        report_path = pa.step6_report(llm, state, competitors)
    finally:
        pa._write_summary = original_summary

    pa.banner("DONE", "Summary")
    pa.info(f"Trials analysed: {len(state.trials)} | Competitors: {len(competitors)} | "
            f"High threats: {sum(c.threat == 'High' for c in competitors)}")
    pa.info(f"Safeguard interventions: {len(state.safeguard_log)}")
    pa.info(f"Report saved: {report_path}")

    trials = []
    for t in state.trials.values():
        row = asdict(t)
        row.update(url=t.url, phase_label=t.phase_label)
        trials.append(row)
    result = {
        "meta": {"disease": state.disease, "our_product": state.our_product,
                 "our_mechanism": state.our_mechanism,
                 "generated": datetime.now().strftime("%d %b %Y %H:%M"),
                 "models": sorted(state.models_used),
                 "test_mode": isinstance(llm, pa.MockGemma),
                 "duration_s": int(time.time() - console.started),
                 "report_path": str(report_path),
                 "max_rounds": pa.MAX_FOLLOW_UP_ROUNDS},
        "plan": state.plan,
        "searches_done": [list(s) for s in state.searches_done],
        "decision_log": state.decision_log,
        "safeguard_log": state.safeguard_log,
        "summary": captured.get("summary", ""),
        "competitors": [asdict(c) for c in competitors],
        "trials": trials,
        "console": console.lines,
    }
    # Save the run so it can be reopened later without calling Gemma again.
    Path(report_path).with_suffix(".json").write_text(json.dumps(result, indent=1),
                                                      encoding="utf-8")
    return result


def saved_runs() -> list[Path]:
    if not pa.REPORTS_DIR.exists():
        return []
    return sorted(pa.REPORTS_DIR.glob("pipeline_*.json"), key=lambda p: p.stat().st_mtime,
                  reverse=True)


# =============================================================================
# 4. SIDEBAR: INPUTS
# =============================================================================

DEMO = {"disease": "psoriasis", "product": "Product X", "mechanism": "oral TYK2 inhibitor"}
for key, value in DEMO.items():
    st.session_state.setdefault(f"in_{key}", value)

with st.sidebar:
    st.markdown("### New analysis")
    st.caption("Describe the indication and the asset you are defending.")
    with st.form("inputs"):
        disease = st.text_input("Disease or indication *", key="in_disease",
                                help="As used in trial registries, e.g. psoriasis, atopic "
                                     "dermatitis, ulcerative colitis.")
        product = st.text_input("Our product", key="in_product",
                                help="Name or code of the asset (optional).")
        mechanism = st.text_input("Our mechanism of action", key="in_mechanism",
                                  help="Drives the M score (up to 40 of 100 points), e.g. "
                                       "'oral TYK2 inhibitor'. Leave blank for a neutral "
                                       "landscape view.")
        with st.expander("Advanced settings"):
            rounds = st.slider("Follow-up search rounds (STEP 4 cap)", 0, 3,
                               pa.MAX_FOLLOW_UP_ROUNDS,
                               help="GUARD 8: the decide-search loop always ends after this.")
            test_mode = st.toggle("Test mode (no Gemma calls)", value=False,
                                  help="Uses the built-in fake Gemma to check the pipeline. "
                                       "Results are not meaningful.")
        submitted = st.form_submit_button("Run analysis", type="primary",
                                          width="stretch")
    st.caption("A full run takes about 5 to 20 minutes, depending on how busy Google's "
               "Gemma service is. Keep this tab open.")

    runs = saved_runs()
    st.markdown("### Saved analyses")
    if runs:
        labels = {}
        for p in runs:
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
                labels[p] = f"{meta['disease'].title()} · {meta['generated']}" + \
                            (" (test)" if meta.get("test_mode") else "")
            except (OSError, ValueError, KeyError):
                continue
        choice = st.selectbox("Open a previous run", list(labels), format_func=labels.get,
                              index=None, placeholder="Choose a saved run")
        if choice and st.button("Open", width="stretch"):
            st.session_state.result = json.loads(choice.read_text(encoding="utf-8"))
            st.rerun()
    else:
        st.caption("Finished runs appear here, so you can reopen them without re-running.")


# =============================================================================
# 5. RUN (with live progress)
# =============================================================================

if submitted:
    if not disease.strip():
        st.sidebar.error("Please enter a disease or indication.")
    else:
        pa.MAX_FOLLOW_UP_ROUNDS = rounds
        st.markdown(f"#### Running analysis: {esc(disease.strip().title())}")
        stepper_box, status_box = st.empty(), st.empty()
        st.markdown(f"**Agent console** <span class='muted'>(newest line first; "
                    f"<span style='color:#B7791F'>warnings</span> and "
                    f"<span style='color:#6B46C1'>[GUARD] safeguard events</span> "
                    f"highlighted)</span>", unsafe_allow_html=True)
        console_box = st.empty()
        console = LiveConsole(stepper_box, status_box, console_box, sys.__stdout__)
        old_stdout = sys.stdout
        sys.stdout = console
        try:
            llm = make_llm(test_mode)
            result = run_agent_for_ui(llm, disease, product, mechanism, console)
        except RuntimeError as exc:
            result = None
            sys.stdout = old_stdout
            st.error(f"The agent stopped: {exc}")
        finally:
            sys.stdout = old_stdout
        if result:
            st.session_state.result = result
            st.rerun()
        elif result is None and console.lines:
            st.warning("No results to show. See the console above for the reason.")
        st.stop()


# =============================================================================
# 6. WELCOME PAGE (before any run)
# =============================================================================

result = st.session_state.get("result")

if not result:
    st.markdown("#### How the agent works")
    st.markdown(stepper_html(None, [0] * len(STEPS)), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"""<div class="card"><h4>Agentic loop</h4><div class="muted">
        Steps 2 to 4 repeat: after each search Gemma reviews what is missing (unsearched
        drug classes, unknown mechanisms) and chooses the next search itself, within a hard
        cap of {pa.MAX_FOLLOW_UP_ROUNDS} follow-up rounds.</div></div>""", unsafe_allow_html=True)
    c2.markdown(f"""<div class="card"><h4>Threat score (out of 100)</h4><div class="muted">
        <b>P</b> phase, up to 30 {badge('fact')}<br><b>T</b> time to primary completion,
        up to 20 {badge('fact')}<br><b>M</b> mechanism closeness to ours, up to 40
        {badge('inference')}<br><b>S</b> industry sponsor, 10 {badge('fact')}<br>
        High 75+, Medium 55 to 74, Low under 55.</div></div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="card"><h4>Evidence discipline</h4><div class="muted">
        {badge('fact')} fields come only from the ClinicalTrials.gov record.
        {badge('inference')} fields are Gemma's interpretation and should be checked.
        Eight coded safeguards validate every Gemma answer and every cited NCT ID.
        </div></div>""", unsafe_allow_html=True)
    st.info("Enter an indication in the left panel and press **Run analysis**, or open a "
            "saved analysis. The demo case (psoriasis, oral TYK2 inhibitor) is pre-filled.")
    st.markdown('<div class="disclaimer">Screening aid for qualified pharmaceutical '
                'professionals. Not a forecast of approval, launch timing or sales. Covers '
                'active Phase 2/3 interventional drug trials on ClinicalTrials.gov only.</div>',
                unsafe_allow_html=True)
    st.stop()


# =============================================================================
# 7. RESULTS
# =============================================================================

import altair as alt     # bundled with Streamlit
import pandas as pd      # bundled with Streamlit

meta = result["meta"]
comps = pd.DataFrame(result["competitors"])
trials = pd.DataFrame(result["trials"])
if comps.empty:
    st.warning("This run found no competitors.")
    st.stop()

comps.insert(0, "rank", range(1, len(comps) + 1))
parts = comps["score_breakdown"].str.extract(r"P(\d+) \+ T(\d+) \+ M(\d+) \+ S(\d+)").astype(int)
comps[["P", "T", "M", "S"]] = parts.values
comps["n_trials"] = comps["nct_ids"].apply(len)
comps["evidence_url"] = comps["nct_ids"].apply(lambda ids: pa.CT_STUDY_URL.format(nct_id=ids[0]))
counts = comps["threat"].value_counts()

# ---- context strip -----------------------------------------------------------
models = ", ".join(meta["models"]) or "n/a"
st.markdown(f"""<div class="context-strip">
  <div><small>Indication</small><b>{esc(meta['disease'].title())}</b></div>
  <div><small>Our product</small><b>{esc(meta['our_product'] or 'not given')}</b></div>
  <div><small>Our mechanism</small><b>{esc(meta['our_mechanism'] or 'not given')}</b></div>
  <div><small>Run</small><b>{meta['generated']}</b></div>
  <div><small>Model</small><b>{esc(models)}</b></div>
  <div><small>Data source</small><b>ClinicalTrials.gov API v2 (live)</b></div>
</div>""", unsafe_allow_html=True)
if meta.get("test_mode"):
    st.warning("Test mode run: Gemma was not called, so mechanisms and closeness are "
               "placeholders. Do not use these results.")

# ---- headline numbers ---------------------------------------------------------
ireland = comps[comps["ireland_sites"]]
k = st.columns(7)
k[0].markdown(kpi("Trials analysed", len(trials), "active Phase 2/3 drug trials"),
              unsafe_allow_html=True)
k[1].markdown(kpi("Competitors", len(comps), f"{len(result['searches_done'])} searches run"),
              unsafe_allow_html=True)
for col, level in zip(k[2:5], ("High", "Medium", "Low")):
    col.markdown(kpi(f"{level} threat", int(counts.get(level, 0)),
                     {"High": "score 75+", "Medium": "score 55 to 74", "Low": "under 55"}[level],
                     THREAT_STYLE[level][0]), unsafe_allow_html=True)
k[5].markdown(kpi("Ireland", len(ireland), "competitors with Irish sites", TEAL),
              unsafe_allow_html=True)
k[6].markdown(kpi("Safeguards", len(result["safeguard_log"]), "times a GUARD stepped in",
                  "#6B46C1"), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["Executive summary", "Threat assessment", "Competitor dossier",
                "Evidence & citations", "Ireland footprint", "Agent reasoning",
                "Safeguards & data quality"])

# ---- tab 1: executive summary ---------------------------------------------------
with tabs[0]:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"#### Executive summary {badge('inference')}", unsafe_allow_html=True)
        st.caption("Written by Gemma from the threat table only. Every trial ID was checked "
                   "in code against the registry results (GUARD 5); uncited bullets are flagged.")
        st.markdown(result["summary"] or "_No summary this run._")
    with right:
        st.markdown("#### Top 5 threats")
        for _, c in comps.head(5).iterrows():
            st.markdown(f"""<div class="card" style="margin-bottom:8px">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <b style="color:{NAVY}">{c['rank']}. {esc(c['drug'])}</b>
                <span>{threat_pill(c['threat'])} <b>{c['score']}</b>/100</span></div>
              <div class="muted">{esc(c['sponsor'])} · {c['best_phase']} · primary completion
                {c['earliest_completion']}</div>
              <div class="muted">{esc(c['mechanism'])} · closeness: <b>{c['closeness']}</b></div>
              <div class="muted">score: <code>{c['score_breakdown']}</code></div></div>""",
                        unsafe_allow_html=True)

# ---- tab 2: threat assessment -----------------------------------------------------
with tabs[1]:
    st.markdown(f"""<div class="muted" style="margin-bottom:8px">
      <b>Score</b> = <b>P</b> phase (30) {badge('fact')} + <b>T</b> timing (20) {badge('fact')}
      + <b>M</b> mechanism closeness (40) {badge('inference')} + <b>S</b> industry sponsor (10)
      {badge('fact')}. Column headers marked <b>[F]</b> are FACT from the registry,
      <b>[I]</b> are INFERENCE by Gemma.</div>""", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([2, 2, 1.2, 2])
    levels = f1.multiselect("Threat level", ["High", "Medium", "Low"],
                            default=["High", "Medium", "Low"])
    closeness_options = sorted(comps["closeness"].unique())
    close_sel = f2.multiselect("Closeness to our mechanism", closeness_options,
                               default=closeness_options)
    irl_only = f3.toggle("Irish sites only")
    query = f4.text_input("Search drug, sponsor or mechanism", placeholder="e.g. TYK2")

    view = comps[comps["threat"].isin(levels) & comps["closeness"].isin(close_sel)]
    if irl_only:
        view = view[view["ireland_sites"]]
    if query:
        mask = view[["drug", "sponsor", "mechanism"]].apply(
            lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
        view = view[mask]
    st.caption(f"Showing {len(view)} of {len(comps)} competitors.")

    table = view[["rank", "drug", "threat", "score", "P", "T", "M", "S", "sponsor",
                  "best_phase", "earliest_completion", "mechanism", "mechanism_source",
                  "closeness", "closeness_rationale", "ireland_sites", "n_trials",
                  "evidence_url"]]

    def colour_threat(value):
        fg, bg = THREAT_STYLE.get(value, ("#333", "#fff"))
        return f"color:{fg};background-color:{bg};font-weight:700"

    st.dataframe(
        table.style.map(colour_threat, subset=["threat"]),
        hide_index=True, width="stretch", height=min(560, 35 * (len(table) + 1) + 3),
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "drug": st.column_config.TextColumn("Drug [I]", help="Named by Gemma, checked "
                                                "against the trial's own intervention names (GUARD 3)."),
            "sponsor": "Sponsor [F]",
            "best_phase": st.column_config.TextColumn("Phase [F]", width="small"),
            "earliest_completion": st.column_config.TextColumn("Primary completion [F]"),
            "mechanism": st.column_config.TextColumn("Mechanism [I]"),
            "mechanism_source": st.column_config.TextColumn(
                "Mechanism source", help="registry = stated in the record and checked "
                "(GUARD 4); model knowledge = Gemma's own knowledge, verify it."),
            "closeness": st.column_config.TextColumn("Closeness [I]"),
            "closeness_rationale": st.column_config.TextColumn("Closeness rationale [I]"),
            "P": st.column_config.NumberColumn("P /30", width="small"),
            "T": st.column_config.NumberColumn("T /20", width="small"),
            "M": st.column_config.NumberColumn("M /40", width="small"),
            "S": st.column_config.NumberColumn("S /10", width="small"),
            "score": st.column_config.ProgressColumn("Score /100", min_value=0, max_value=100,
                                                     format="%d"),
            "threat": st.column_config.TextColumn("Threat"),
            "ireland_sites": st.column_config.CheckboxColumn("Irish sites [F]"),
            "n_trials": st.column_config.NumberColumn("Trials", width="small"),
            "evidence_url": st.column_config.LinkColumn(
                "Lead evidence [F]", display_text=r"https://clinicaltrials\.gov/study/(NCT\d+)",
                help="Opens the trial on ClinicalTrials.gov. All trial IDs are in the "
                     "Evidence tab."),
        })

    st.markdown("#### Score breakdown, top 15 shown")
    st.caption("Each bar is one competitor's score split into its four parts. Hover for values.")
    top = view.head(15)
    if not top.empty:
        long = top.melt(id_vars=["drug", "score", "threat"], value_vars=["P", "T", "M", "S"],
                        var_name="part", value_name="points")
        names = {"P": "P phase (FACT)", "T": "T timing (FACT)",
                 "M": "M mechanism closeness (INFERENCE)", "S": "S industry sponsor (FACT)"}
        long["component"] = long["part"].map(names)
        long["order"] = long["part"].map({"P": 0, "T": 1, "M": 2, "S": 3})
        chart = (
            alt.Chart(long)
            .mark_bar(size=18, stroke="white", strokeWidth=2)
            .encode(
                y=alt.Y("drug:N", sort=list(top["drug"]), title=None,
                        axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                x=alt.X("sum(points):Q", title="Threat score (out of 100)",
                        scale=alt.Scale(domain=[0, 100]),
                        axis=alt.Axis(grid=True, gridColor="#EEF1F4")),
                color=alt.Color("component:N", title=None,
                                scale=alt.Scale(domain=list(names.values()),
                                                range=["#257de0", "#f47230", "#00b894", "#f2a600"]),
                                legend=alt.Legend(orient="top", labelLimit=320)),
                order=alt.Order("order:Q"),
                tooltip=[alt.Tooltip("drug:N", title="Drug"),
                         alt.Tooltip("component:N", title="Part"),
                         alt.Tooltip("points:Q", title="Points"),
                         alt.Tooltip("score:Q", title="Total"),
                         alt.Tooltip("threat:N", title="Threat")])
            .properties(height=max(160, 34 * len(top)))
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, width="stretch")

    d1, d2 = st.columns(2)
    d1.download_button("Download threat table (CSV)",
                       table.drop(columns=["evidence_url"]).assign(
                           nct_ids=view["nct_ids"].apply(", ".join)).to_csv(index=False),
                       file_name=f"threat_table_{meta['disease'].replace(' ', '_')}.csv",
                       mime="text/csv", width="stretch")
    report_file = Path(meta["report_path"])
    if report_file.exists():
        d2.download_button("Download full briefing (Markdown)", report_file.read_text("utf-8"),
                           file_name=report_file.name, mime="text/markdown",
                           width="stretch")

# ---- tab 3: competitor dossier ----------------------------------------------------
with tabs[2]:
    pick = st.selectbox("Competitor", comps.index,
                        format_func=lambda i: f"{comps.at[i, 'rank']}. {comps.at[i, 'drug']} "
                                              f"({comps.at[i, 'sponsor']}), "
                                              f"{comps.at[i, 'threat']} {comps.at[i, 'score']}")
    c = comps.loc[pick]
    st.markdown(f"### {esc(c['drug'])} &nbsp;{threat_pill(c['threat'])} "
                f"<span class='muted'>{c['score']}/100 · {c['score_breakdown']}</span>",
                unsafe_allow_html=True)
    a, b, s = st.columns([1.1, 1.1, 1], gap="large")
    with a:
        st.markdown(f"#### Registry facts {badge('fact')}", unsafe_allow_html=True)
        st.markdown(kv_table([("Lead sponsor", c["sponsor"]),
                              ("Most advanced phase", c["best_phase"]),
                              ("Earliest primary completion", c["earliest_completion"]),
                              ("Trials in this analysis", c["n_trials"]),
                              ("Trial site in Ireland", "Yes" if c["ireland_sites"] else "No")]),
                    unsafe_allow_html=True)
    with b:
        st.markdown(f"#### Gemma's interpretation {badge('inference')}", unsafe_allow_html=True)
        st.markdown(kv_table([("Mechanism", c["mechanism"]),
                              ("Mechanism source", c["mechanism_source"]),
                              ("Closeness to ours", c["closeness"]),
                              ("Why", c["closeness_rationale"] or "–")]),
                    unsafe_allow_html=True)
        if c["mechanism_source"] == "model knowledge":
            st.caption("⚠ Mechanism is from Gemma's own knowledge, not the registry record. "
                       "Verify before use.")
    with s:
        st.markdown("#### Score build-up")
        for part, label, top_pts in (("P", "Phase", 30), ("T", "Timing", 20),
                                     ("M", "Mechanism closeness", 40), ("S", "Industry sponsor", 10)):
            st.progress(int(c[part]) / top_pts, text=f"{part} {label}: {int(c[part])} / {top_pts}")
    st.markdown(f"#### Supporting trials {badge('fact')}", unsafe_allow_html=True)
    own = trials[trials["nct_id"].isin(c["nct_ids"])]
    st.dataframe(own[["url", "title", "phase_label", "status", "sponsor", "primary_completion",
                      "countries"]], hide_index=True, width="stretch",
                 column_config={
                     "url": st.column_config.LinkColumn(
                         "NCT ID", display_text=r"https://clinicaltrials\.gov/study/(NCT\d+)"),
                     "title": "Title", "phase_label": "Phase", "status": "Status",
                     "sponsor": "Sponsor", "primary_completion": "Primary completion",
                     "countries": st.column_config.ListColumn("Countries with sites")})

# ---- tab 4: evidence -----------------------------------------------------------------
with tabs[3]:
    st.markdown(f"Every trial the agent used. Registry fields {badge('fact')} come straight "
                f"from the ClinicalTrials.gov API; drug and mechanism {badge('inference')} were "
                f"added by Gemma and checked by GUARDS 3 and 4.", unsafe_allow_html=True)
    e1, e2 = st.columns([2, 3])
    phase_sel = e1.multiselect("Phase", sorted(trials["phase_label"].unique()),
                               default=sorted(trials["phase_label"].unique()))
    text = e2.text_input("Search title, drug or sponsor", key="ev_search")
    ev = trials[trials["phase_label"].isin(phase_sel)]
    if text:
        ev = ev[ev[["title", "drug", "sponsor"]].apply(
            lambda col: col.str.contains(text, case=False, regex=False)).any(axis=1)]
    st.caption(f"{len(ev)} of {len(trials)} trials.")
    st.dataframe(
        ev[["url", "title", "phase_label", "status", "sponsor", "sponsor_class",
            "primary_completion", "drug", "mechanism", "mechanism_source", "countries",
            "found_by"]],
        hide_index=True, width="stretch", height=560,
        column_config={
            "url": st.column_config.LinkColumn(
                "NCT ID [F]", display_text=r"https://clinicaltrials\.gov/study/(NCT\d+)"),
            "title": "Title [F]", "phase_label": "Phase [F]", "status": "Status [F]",
            "sponsor": "Sponsor [F]", "sponsor_class": "Sponsor type [F]",
            "primary_completion": "Primary completion [F]", "drug": "Drug [I]",
            "mechanism": "Mechanism [I]", "mechanism_source": "Mechanism source",
            "countries": st.column_config.ListColumn("Countries [F]"),
            "found_by": "Found by search"})

# ---- tab 5: Ireland ---------------------------------------------------------------------
with tabs[4]:
    irish_trials = trials[trials["countries"].apply(lambda cs: "Ireland" in cs)]
    i1, i2, i3 = st.columns(3)
    i1.markdown(kpi("Competitors with Irish sites", len(ireland), f"of {len(comps)}", TEAL),
                unsafe_allow_html=True)
    i2.markdown(kpi("Trials with Irish sites", len(irish_trials), f"of {len(trials)}", TEAL),
                unsafe_allow_html=True)
    i3.markdown(kpi("High-threat with Irish sites", int((ireland["threat"] == "High").sum()),
                    "most relevant for Irish teams", THREAT_STYLE["High"][0]),
                unsafe_allow_html=True)
    st.write("")
    if True:
        st.markdown(f"#### Competitors recruiting in Ireland {badge('fact')}",
                    unsafe_allow_html=True)
        st.caption("Relevant to Irish medical affairs (investigator overlap, site competition) "
                   "and market access (likely HTA submissions).")
        if ireland.empty:
            st.info("No competitor in this analysis lists a trial site in Ireland.")
        else:
            irl = ireland.copy()
            irl["irish_trials"] = irl["nct_ids"].apply(
                lambda ids: ", ".join(i for i in ids if i in set(irish_trials["nct_id"])))
            st.dataframe(irl[["rank", "drug", "sponsor", "best_phase", "mechanism", "score",
                              "threat", "irish_trials"]].style.map(colour_threat, subset=["threat"]),
                         hide_index=True, width="stretch",
                         column_config={"rank": "#", "drug": "Drug", "sponsor": "Sponsor",
                                        "best_phase": "Phase", "mechanism": "Mechanism [I]",
                                        "score": st.column_config.ProgressColumn(
                                            "Score", min_value=0, max_value=100, format="%d"),
                                        "threat": "Threat", "irish_trials": "Trials with Irish sites"})
    left, _ = st.columns([3, 2])
    with left:
        st.markdown("#### Where the trials run")
        st.caption("Countries by number of trials with at least one site. Ireland highlighted.")
        country_counts = trials.explode("countries")["countries"].dropna().value_counts()
        top_c = country_counts.head(12)
        if "Ireland" in country_counts and "Ireland" not in top_c:
            top_c = pd.concat([top_c, country_counts[["Ireland"]]])
        cdf = top_c.rename_axis("country").reset_index(name="trials")
        cdf["is_ireland"] = cdf["country"].eq("Ireland").map({True: "Ireland", False: "Other"})
        if not cdf.empty:
            st.altair_chart(
                alt.Chart(cdf).mark_bar(size=20).encode(
                    y=alt.Y("country:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                    x=alt.X("trials:Q", title="Trials with a site there",
                            axis=alt.Axis(grid=True, gridColor="#EEF1F4", tickMinStep=1)),
                    color=alt.Color("is_ireland:N", legend=None,
                                    scale=alt.Scale(domain=["Ireland", "Other"],
                                                    range=[TEAL, "#B8C4CF"])),
                    tooltip=["country", "trials"])
                .properties(height=max(180, 36 * len(cdf))).configure_view(strokeWidth=0),
                width="stretch")

# ---- tab 6: agent reasoning ------------------------------------------------------------
with tabs[5]:
    plan = result["plan"]
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(f"#### STEP 1 plan {badge('inference')}", unsafe_allow_html=True)
        st.markdown("**Condition terms:** " + ", ".join(f"`{t}`" for t in plan.get("condition_terms", [])))
        st.markdown("**Drug-class terms:** " + (", ".join(f"`{t}`" for t in plan.get("intervention_terms", [])) or "none"))
        st.markdown(f"**Rationale:** {plan.get('rationale', '')}")
        st.markdown("#### Searches run, in order")
        for n, (field_name, term) in enumerate(result["searches_done"], start=1):
            where = "condition" if field_name == "condition" else f"drug class within {meta['disease']}"
            st.markdown(f"{n}. **{term}** <span class='muted'>({where})</span>",
                        unsafe_allow_html=True)
        st.caption(f"Follow-up rounds allowed: {meta.get('max_rounds', pa.MAX_FOLLOW_UP_ROUNDS)} "
                   f"(GUARD 8). Run time: {meta['duration_s'] // 60}m {meta['duration_s'] % 60}s.")
    with right:
        st.markdown("#### Decision log")
        st.caption("Gemma's own choices at each point of the loop: why it searched further "
                   "or stopped.")
        items = "".join(f'<div class="item"><b>{esc(entry.split(":", 1)[0])}</b>'
                        f'{":" if ":" in entry else ""}{esc(entry.split(":", 1)[1]) if ":" in entry else ""}</div>'
                        for entry in result["decision_log"])
        st.markdown(f'<div class="timeline">{items}</div>', unsafe_allow_html=True)
    with st.expander("Full agent console from this run", expanded=False):
        st.markdown(console_html(result.get("console", [])), unsafe_allow_html=True)

# ---- tab 7: safeguards ---------------------------------------------------------------
with tabs[6]:
    unknown_mech = int((trials["mechanism"] == "unknown").sum())
    unknown_date = int((trials["primary_completion"] == "unknown").sum())
    src = trials["mechanism_source"].value_counts()
    q = st.columns(4)
    q[0].markdown(kpi("Safeguard events", len(result["safeguard_log"]), "this run", "#6B46C1"),
                  unsafe_allow_html=True)
    q[1].markdown(kpi("Mechanism from registry", int(src.get("registry", 0)),
                      "stated in the record, checked", TEAL), unsafe_allow_html=True)
    q[2].markdown(kpi("Mechanism from model", int(src.get("model knowledge", 0)),
                      "Gemma's knowledge, verify", "#B7791F"), unsafe_allow_html=True)
    q[3].markdown(kpi("Unknown fields", f"{unknown_mech} / {unknown_date}",
                      "mechanism / completion date", "#5B6B7B"), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### The eight safeguards in the code")
        guards = pd.DataFrame([
            (1, "Valid JSON", "Every Gemma answer must be JSON of the expected shape; otherwise it is asked again with the error."),
            (2, "Facts from the API only", "Phase, sponsor, dates and trial IDs never come from Gemma."),
            (3, "Drug name in the record", "Gemma may only name a drug that appears in that trial's own record."),
            (4, "Mechanism source checked", "A 'registry' mechanism must be supported by the record text, else relabelled 'model knowledge'."),
            (5, "Citations verified", "Every NCT ID is checked against the IDs the API returned; unverified IDs are removed."),
            (6, "No guessing", "Missing fields are shown as 'unknown'."),
            (7, "FACT vs INFERENCE", "Registry facts and Gemma's interpretation are labelled separately; uncited claims are flagged."),
            (8, "Bounded loop", "The decide-search loop is capped, skips repeats and stops when nothing new is found."),
        ], columns=["GUARD", "Safeguard", "What it does"])
        rows = "".join(f'<tr><td style="font-weight:700;color:#6B46C1;white-space:nowrap">GUARD {n}</td>'
                       f'<td style="font-weight:600;color:{NAVY}">{name}</td><td>{what}</td></tr>'
                       for n, name, what in guards.itertuples(index=False))
        st.markdown(f'<table style="width:100%;font-size:0.86rem">{rows}</table>',
                    unsafe_allow_html=True)
    with right:
        st.markdown("#### Safeguard events this run")
        if result["safeguard_log"]:
            for entry in result["safeguard_log"]:
                st.markdown(f"- {esc(entry)}")
        else:
            st.success("No safeguard had to step in during this run.")
    st.markdown("#### Limitations")
    st.markdown("""
- Only **active Phase 2 and Phase 3 interventional drug trials on ClinicalTrials.gov** are covered.
  Trials only on the EU CTIS register, or not yet registered, are missing.
- Mechanisms labelled *model knowledge* come from Gemma, not the registry, and must be verified.
- "Related" closeness is broad (same pathway or same patient choice), so it can group direct rivals
  with the wider market. Check the closeness rationale for top-ranked drugs.
- The threat score is a **screening aid**, not a forecast of approval, launch timing or sales.
""")

st.markdown('<div class="disclaimer">Screening aid for qualified pharmaceutical professionals. '
            'FACT = ClinicalTrials.gov record. INFERENCE = Gemma\'s interpretation, to be '
            f'verified by an analyst. Briefing file: {esc(meta["report_path"])}</div>',
            unsafe_allow_html=True)
