import csv
import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from models.model_loader import DRAFT, TARGETS, load_models
from src.normal_generation import normal_generation
from src.speculative_generation import speculative_generation
from visualization.token_visualizer import render_rounds

RESULTS = Path(__file__).parent / "results" / "benchmark_results.csv"

st.set_page_config(page_title="SpecuLite", page_icon="🎀", layout="wide")
st.markdown("""<style>
.stApp{background:linear-gradient(160deg,#fff0f6,#f3edff)}
h1,h2,h3{color:#9d2b68}
.stButton>button{border-radius:999px;font-weight:700;padding:.5rem 2rem}
[data-testid="stMetric"]{background:#fff;border-radius:18px;padding:14px;
box-shadow:0 6px 18px #d6458b22}
</style>""", unsafe_allow_html=True)

st.title("🎀 SpecuLite")
st.write("🤖 A small model guesses. 🐱 A bigger model checks. See what gets accepted.")


@st.cache_resource(show_spinner="Loading models (first run downloads them)…")
def get_models(name):
    return load_models(name)


with st.sidebar:
    target_name = st.selectbox("Target model", TARGETS,
                               help="Medium and large are much bigger downloads.")
    st.caption(f"Draft model: {DRAFT}")
    k = st.slider("Draft tokens per round (k)", 1, 10, 4)
    max_new = st.slider("New tokens", 10, 150, 50)
    trials = st.slider("Timing trials", 1, 5, 3)

prompt = st.text_area("Your prompt", "The future of artificial intelligence is")

if st.button("Generate ✨", type="primary"):
    if not prompt.strip():
        st.warning("Type a prompt first.")
        st.stop()
    tok, draft, target, device = get_models(target_name)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] + max_new + k > 1024:
        st.warning("Prompt is too long for GPT-2. Shorten it.")
        st.stop()
    eos = tok.eos_token_id
    with st.spinner("Generating…"):
        # Warm-up so the first timed run is not unfairly slow.
        normal_generation(ids, target, 3, eos, device)
        speculative_generation(ids, draft, target, k, 3, eos, device)
        normal, spec = [], []
        for _ in range(trials):
            normal.append(normal_generation(ids, target, max_new, eos, device))
            spec.append(speculative_generation(ids, draft, target, k, max_new, eos, device))
    n, s = normal[-1], spec[-1]
    nt = sum(r["time"] for r in normal) / trials
    st_ = sum(r["time"] for r in spec) / trials
    row = {"when": datetime.datetime.now().isoformat(timespec="seconds"),
           "prompt": prompt, "target": target_name, "device": device, "k": k,
           "tokens": s["tokens"], "normal_s": round(nt, 3), "spec_s": round(st_, 3),
           "speedup": round(nt / st_, 2), "acceptance": round(s["acceptance"], 3)}
    new_file = not RESULTS.exists()
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row)
        if new_file:
            w.writeheader()
        w.writerow(row)
    st.session_state.result = (n, s, row, tok)

if "result" in st.session_state:
    n, s, row, tok = st.session_state.result
    c = st.columns(4)
    c[0].metric("Normal time", f"{row['normal_s']} s")
    c[1].metric("Speculative time", f"{row['spec_s']} s")
    c[2].metric("Speedup", f"{row['speedup']}×")
    c[3].metric("Acceptance rate", f"{row['acceptance']:.0%}")
    if row["speedup"] < 1:
        st.info("Speculative was slower here. This is normal when the draft model is "
                "nearly as large as the target or acceptance is low.")

    left, right = st.columns(2)
    for col, title, r in ((left, "Normal", n), (right, "Speculative", s)):
        col.subheader(title)
        col.text(tok.decode(r["ids"]))
        col.caption(f"{r['tokens']} tokens, {r['target_calls']} target forward passes")
    st.write("✅ Outputs match." if n["ids"] == s["ids"]
             else "⚠️ Outputs differ slightly (floating-point rounding can cause this).")

    data = pd.DataFrame({"Method": ["Normal", "Speculative"],
                         "Tokens per second": [row["tokens"] / row["normal_s"],
                                               row["tokens"] / row["spec_s"]]})
    st.plotly_chart(px.bar(data, x="Method", y="Tokens per second", color="Method",
                           color_discrete_sequence=["#b79cf0", "#ec70a9"]))
    st.subheader("Token visualizer")
    st.caption("✓ accepted  ✗ rejected  – discarded after a rejection  ★ added by target")
    st.markdown(render_rounds(s["rounds"], tok), unsafe_allow_html=True)

if RESULTS.exists():
    with st.expander("Experiment history"):
        history = pd.read_csv(RESULTS)
        st.dataframe(history)
        st.download_button("Download CSV", history.to_csv(index=False), "results.csv")
