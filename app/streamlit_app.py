"""PromptlyTech Precision RAG — web UI.  Run: ``streamlit run app/streamlit_app.py``"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from promptly.config import DEFAULT_DESCRIPTION, DEFAULT_SCENARIOS, Settings
from promptly.evaldata import generate_rag_cases, generate_task_cases, merge_cases
from promptly.generation import generate_prompts
from promptly.pipeline import build_rag, run_pipeline

st.set_page_config(page_title="Precision RAG — Prompt Arena", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner=False)
def system():
    return build_rag(Settings())


settings = Settings()
llm, corpus, rag, router = system()

st.title("🎯 Precision RAG — Prompt Arena")
st.caption(f"LLM backend: **{llm.name}** · embeddings: **{settings.embedding_backend}** · knowledge base: {len(corpus)} documents")

with st.sidebar:
    st.header("1 · Describe your task")
    description = st.text_area("Task description", DEFAULT_DESCRIPTION, height=160)
    raw = st.text_area("Scenarios (JSON list of {input, expected})", json.dumps(DEFAULT_SCENARIOS, indent=2), height=220)
    try:
        scenarios = json.loads(raw)
        ok = all("input" in s and "expected" in s for s in scenarios)
    except Exception:
        scenarios, ok = [], False
    if not ok:
        st.error("Scenarios must be a JSON list of objects with 'input' and 'expected'.")
    st.header("2 · Arena settings")
    n_cand = st.slider("Prompt candidates", 4, 20, 12)
    n_battles = st.slider("Monte Carlo battles", 100, 3000, 800, step=100)
    seed = st.number_input("Random seed", value=settings.seed, step=1)
    run = st.button("▶ Run full pipeline", type="primary", disabled=not ok, width="stretch")

if run:
    settings.seed = int(seed)
    with st.spinner("Generating prompts, building evaluation data, running battles…"):
        st.session_state["res"] = run_pipeline(settings, description, scenarios, n_cand, n_battles)

tab_gen, tab_data, tab_rank, tab_dash, tab_ask = st.tabs(["① Prompts", "② Evaluation data", "③ Ranking", "📊 Dashboard", "💬 Ask the RAG"])

with tab_gen:
    if ok:
        cands = generate_prompts(description, scenarios, router, n_cand, settings.min_alignment, int(seed), llm)
        st.dataframe(pd.DataFrame([{"id": c.id, "strategy": c.name, "alignment": c.alignment, "aligned": c.aligned, "source": c.source} for c in cands]), width="stretch", hide_index=True)
        pick = st.selectbox("Inspect a candidate", [f"{c.id} · {c.name}" for c in cands])
        c = next(c for c in cands if pick.startswith(c.id))
        st.code(c.text, language="text")
        st.json(c.alignment_parts)

with tab_data:
    if ok:
        cases = merge_cases(generate_task_cases(description, scenarios, 1, int(seed), corpus), generate_rag_cases(corpus, seed=int(seed), llm=llm))
        df = pd.DataFrame([c.to_dict() for c in cases])
        cat = st.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
        st.dataframe(df[df["category"].isin(cat)], width="stretch", hide_index=True)
        st.download_button("⬇ Download test cases (JSON)", json.dumps([c.to_dict() for c in cases], indent=2), "test_cases.json")

res = st.session_state.get("res")
with tab_rank:
    if not res:
        st.info("Press **Run full pipeline** in the sidebar.")
    else:
        r = res.ranking
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best prompt", res.best.name); c2.metric("Best ELO", f"{r.iloc[0]['elo']:.0f}")
        c3.metric("Test cases", len(res.cases)); c4.metric("Battles", len(res.tournament.battles))
        st.dataframe(r.round(3), width="stretch", hide_index=True)
        st.subheader("Winning prompt"); st.code(res.best.text, language="text")
        st.download_button("⬇ Download ranking (CSV)", r.to_csv(index=False), "ranking.csv")

with tab_dash:
    if res:
        r = res.ranking; names = r.set_index("id")["name"]
        fig = go.Figure(go.Bar(y=r["name"][::-1], x=r["elo"][::-1], orientation="h", error_x=dict(type="data", symmetric=False, array=(r["elo_ci_high"] - r["elo"])[::-1], arrayminus=(r["elo"] - r["elo_ci_low"])[::-1])))
        fig.update_layout(title="ELO ranking (95 % bootstrap CI)", height=400); st.plotly_chart(fig, width="stretch")
        a, b = st.columns(2)
        h = res.tournament.history; cols = list(res.score_matrix.index)
        f2 = go.Figure([go.Scatter(y=h[:, i], mode="lines", name=names[c]) for i, c in enumerate(cols)]); f2.update_layout(title="Rating convergence", height=380)
        a.plotly_chart(f2, width="stretch")
        d = res.category_scores.loc[r["id"]]
        f3 = go.Figure(go.Heatmap(z=d.values, x=list(d.columns), y=[names[i] for i in d.index], colorscale="Blues", zmin=0, zmax=1)); f3.update_layout(title="Score by category", height=380, yaxis_autorange="reversed")
        b.plotly_chart(f3, width="stretch")
        st.subheader("Rank agreement between rating methods (Kendall τ)"); st.dataframe(res.agreement.round(2))
    else:
        st.info("Run the pipeline to populate the dashboard.")

with tab_ask:
    q = st.text_input("Question", "What does the ELO rating system do?")
    prompt = res.best.text if res else "Answer the question using the context."
    st.caption("Using the winning prompt" if res else "Using the minimal baseline prompt (run the pipeline to use the winner)")
    if q:
        out = rag.answer(prompt, q)
        st.markdown(f"**Answer:** {out.answer}")
        with st.expander("Retrieved context"):
            for ch in out.chunks:
                st.markdown(f"**{ch.title}** — {ch.text}")
