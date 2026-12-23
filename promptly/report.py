"""Charts (PNG for documents) and a self-contained interactive HTML dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from .pipeline import PipelineResult

BLUE, TEAL, ORANGE, GREY, RED = "#1F4E79", "#2A9D8F", "#E76F51", "#8D99AE", "#C0392B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.titleweight": "bold", "axes.titlesize": 10})


def _labels(res: PipelineResult, order):
    return [f"{res.ranking.set_index('id').loc[i, 'name']} ({i})" for i in order]


# ------------------------------------------------------------------ PNGs ---
def fig_elo(res: PipelineResult, ax=None):
    r = res.ranking.iloc[::-1]
    ax = ax or plt.subplots(figsize=(6.4, 3.8))[1]
    colors = [GREY if c else (BLUE if rank <= 3 else TEAL) for c, rank in zip(r["control"], r["rank"])]
    ax.barh(r["name"], r["elo"], color=colors, xerr=[r["elo"] - r["elo_ci_low"], r["elo_ci_high"] - r["elo"]],
            error_kw={"ecolor": "#333", "capsize": 2, "lw": 0.9})
    ax.axvline(1000, color="#999", ls="--", lw=0.8)
    ax.set_xlim(max(0, r["elo_ci_low"].min() - 60), r["elo_ci_high"].max() + 30)
    ax.set_xlabel("ELO rating (95 % bootstrap interval)")
    ax.set_title("Prompt ranking after Monte Carlo matchmaking")
    return ax


def fig_history(res: PipelineResult, ax=None):
    ax = ax or plt.subplots(figsize=(6.4, 3.6))[1]
    h, cols = res.tournament.history, list(res.score_matrix.index)
    top = list(res.ranking["id"].head(4)) + [res.ranking[res.ranking["control"]]["id"].iloc[0]] if res.ranking["control"].any() else list(res.ranking["id"].head(5))
    names = res.ranking.set_index("id")["name"]
    for pid in cols:
        ax.plot(h[:, cols.index(pid)], color="#d5dae3", lw=0.8, zorder=1)
    for k, pid in enumerate(dict.fromkeys(top)):
        ax.plot(h[:, cols.index(pid)], lw=1.8, label=names[pid], zorder=2)
    ax.set_xlabel("battles played"); ax.set_ylabel("ELO")
    ax.set_title("Rating convergence"); ax.legend(frameon=False, fontsize=7, ncol=2)
    return ax


def fig_winmatrix(res: PipelineResult, ax=None):
    order = [cols for cols in res.ranking["id"]]
    ids = list(res.score_matrix.index)
    idx = [ids.index(i) for i in order]
    w, g = res.tournament.wins[np.ix_(idx, idx)], res.tournament.games[np.ix_(idx, idx)]
    rate = np.divide(w, g, out=np.full_like(w, np.nan), where=g > 0)
    ax = ax or plt.subplots(figsize=(5.4, 4.6))[1]
    im = ax.imshow(rate, cmap="RdYlGn", vmin=0, vmax=1)
    names = res.ranking["name"].tolist()
    ax.set_xticks(range(len(names)), names, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_title("Head-to-head win rate (row beats column)")
    plt.colorbar(im, ax=ax, fraction=0.04)
    return ax


def fig_categories(res: PipelineResult, ax=None):
    d = res.category_scores.loc[res.ranking["id"]]
    ax = ax or plt.subplots(figsize=(6.0, 4.2))[1]
    im = ax.imshow(d.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(d.shape[1]), d.columns, rotation=30, ha="right")
    ax.set_yticks(range(d.shape[0]), _labels(res, d.index), fontsize=7)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if d.values[i, j] > 0.6 else "#222")
    ax.set_title("Mean composite score by test-case category")
    return ax


def fig_metrics(res: PipelineResult, ax=None):
    m = res.metric_means.loc[res.ranking["id"]]
    ax = ax or plt.subplots(figsize=(6.6, 3.6))[1]
    x, wd = np.arange(len(m)), 0.2
    for k, (col, colr) in enumerate(zip(["correctness", "faithfulness", "relevancy", "brevity"], [BLUE, TEAL, ORANGE, GREY])):
        ax.bar(x + (k - 1.5) * wd, m[col], wd, label=col, color=colr)
    ax.set_xticks(x, res.ranking["name"], rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.set_title("Quality metrics per prompt (ranked by ELO)", pad=22)
    return ax


def fig_agreement(res: PipelineResult, ax=None):
    a = res.agreement
    ax = ax or plt.subplots(figsize=(4.2, 3.6))[1]
    ax.imshow(a.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(a)), a.columns, rotation=30, ha="right"); ax.set_yticks(range(len(a)), a.index)
    for i in range(len(a)):
        for j in range(len(a)):
            ax.text(j, i, f"{a.values[i, j]:.2f}", ha="center", va="center", color="white" if a.values[i, j] > 0.6 else "#222")
    ax.set_title("Rank agreement (Kendall tau)")
    return ax


def fig_alignment(res: PipelineResult, ax=None):
    ax = ax or plt.subplots(figsize=(4.8, 3.6))[1]
    r = res.ranking
    ax.scatter(r["alignment"], r["mean_score"], c=[GREY if c else BLUE for c in r["control"]], s=42)
    for _, row in r.iterrows():
        ax.annotate(row["name"], (row["alignment"], row["mean_score"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("alignment with task description"); ax.set_ylabel("mean composite score"); ax.set_title("Alignment vs. measured quality")
    return ax


def fig_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 50)
    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#333", lw=0.9, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, zorder=3, color="white" if fc in (BLUE, TEAL) else "#111")
    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1.1), zorder=1)
    box(1, 36, 17, 10, "User\n(description +\nscenarios)", "#f1f3f6")
    box(24, 36, 20, 10, "① Prompt generator\nrouter · blocks ·\nmutations · alignment", BLUE)
    box(50, 36, 20, 10, "② Evaluation data\nfactual · scenario ·\nadversarial · typo", BLUE)
    box(76, 36, 22, 10, "③ Arena\nMonte Carlo pairs\nELO · BT · Bayes", BLUE)
    box(1, 18, 17, 10, "Prompt library\n(patterns.yaml /\nfabric)", "#f1f3f6")
    box(24, 18, 20, 10, "Knowledge base\nchunk → embed →\nvector store", TEAL)
    box(50, 18, 20, 10, "RAG pipeline\nretrieve top-k →\nLLM answer", TEAL)
    box(76, 18, 22, 10, "Metrics & judge\ncorrectness · faithfulness\nrelevancy · brevity", TEAL)
    box(24, 2, 20, 9, "FastAPI service\n/v1/*", "#f1f3f6"); box(50, 2, 20, 9, "Streamlit UI\n+ dashboard", "#f1f3f6"); box(76, 2, 22, 9, "Reports\nCSV · JSON · HTML", "#f1f3f6")
    for a in [(18, 41, 24, 41), (44, 41, 50, 41), (70, 41, 76, 41), (18, 23, 24, 23), (44, 23, 50, 23), (70, 23, 76, 23),
              (34, 36, 34, 28), (60, 36, 60, 28), (87, 28, 87, 36), (10, 28, 28, 36), (34, 18, 34, 11), (60, 18, 60, 11), (87, 18, 87, 11)]:
        arrow(*a)
    ax.set_title("PromptlyTech Precision RAG — system architecture", fontweight="bold")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_dashboard(res: PipelineResult, path: Path) -> None:
    fig = plt.figure(figsize=(13, 8.2)); gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.42, height_ratios=[0.35, 1, 1])
    best = res.ranking.iloc[0]; base = res.ranking[res.ranking["control"]].iloc[0] if res.ranking["control"].any() else res.ranking.iloc[-1]
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    kpis = [("Best prompt", best["name"]), ("Best ELO", f"{best['elo']:.0f}"), ("Gain vs baseline", f"+{best['mean_score'] - base['mean_score']:.2f} score"),
            ("Test cases", str(len(res.cases))), ("Battles", str(len(res.tournament.battles))), ("Context recall", f"{res.retrieval['context_recall']:.2f}")]
    for i, (k, v) in enumerate(kpis):
        ax.add_patch(plt.Rectangle((i / 6 + 0.005, 0.05), 0.155, 0.9, fc="#EEF3F9", ec="#c9d5e3", transform=ax.transAxes))
        ax.text(i / 6 + 0.083, 0.68, v, ha="center", va="center", fontsize=13, fontweight="bold", color=BLUE, transform=ax.transAxes)
        ax.text(i / 6 + 0.083, 0.25, k, ha="center", va="center", fontsize=8, color="#444", transform=ax.transAxes)
    fig_elo(res, fig.add_subplot(gs[1, 0:2])); fig_history(res, fig.add_subplot(gs[1, 2]))
    fig_categories(res, fig.add_subplot(gs[2, 0:2])); fig_alignment(res, fig.add_subplot(gs[2, 2]))
    fig.suptitle(f"Precision RAG — prompt arena dashboard  (LLM backend: {res.llm})", fontsize=12, fontweight="bold")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def make_figures(res: PipelineResult, out_dir: Path) -> Dict[str, Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, fn in [("elo_ranking", fig_elo), ("elo_history", fig_history), ("win_matrix", fig_winmatrix), ("category_heatmap", fig_categories),
                     ("metrics", fig_metrics), ("rank_agreement", fig_agreement), ("alignment_vs_quality", fig_alignment)]:
        fig, ax = plt.subplots(figsize=(6.4, 4.0) if name != "win_matrix" else (6.0, 5.0)); fn(res, ax)
        fig.tight_layout(); p = out_dir / f"{name}.png"; fig.savefig(p); plt.close(fig); paths[name] = p
    fig_architecture(out_dir / "architecture.png"); paths["architecture"] = out_dir / "architecture.png"
    fig_dashboard(res, out_dir / "dashboard.png"); paths["dashboard"] = out_dir / "dashboard.png"
    return paths


# ------------------------------------------------------- interactive HTML ---
def make_dashboard_html(res: PipelineResult, path: Path) -> Path:
    r = res.ranking
    figs = []
    f = go.Figure(go.Bar(y=r["name"][::-1], x=r["elo"][::-1], orientation="h", marker_color=[GREY if c else BLUE for c in r["control"][::-1]],
                         error_x=dict(type="data", symmetric=False, array=(r["elo_ci_high"] - r["elo"])[::-1], arrayminus=(r["elo"] - r["elo_ci_low"])[::-1])))
    f.update_layout(title="ELO ranking (95 % bootstrap CI)", height=420, margin=dict(l=130)); figs.append(f)
    h, cols, names = res.tournament.history, list(res.score_matrix.index), r.set_index("id")["name"]
    f = go.Figure([go.Scatter(y=h[:, i], mode="lines", name=names[c]) for i, c in enumerate(cols)])
    f.update_layout(title="Rating convergence over battles", height=420, xaxis_title="battle", yaxis_title="ELO"); figs.append(f)
    d = res.category_scores.loc[r["id"]]
    f = go.Figure(go.Heatmap(z=d.values, x=list(d.columns), y=[names[i] for i in d.index], colorscale="Blues", zmin=0, zmax=1, text=np.round(d.values, 2), texttemplate="%{text}"))
    f.update_layout(title="Mean score by test-case category", height=440, yaxis_autorange="reversed", margin=dict(l=130)); figs.append(f)
    m = res.metric_means.loc[r["id"]]
    f = go.Figure([go.Bar(name=c, x=[names[i] for i in m.index], y=m[c]) for c in ["correctness", "faithfulness", "relevancy", "brevity"]])
    f.update_layout(title="Quality metrics per prompt", barmode="group", height=420); figs.append(f)
    tbl = r.round(3).copy()
    f = go.Figure(go.Table(header=dict(values=list(tbl.columns), fill_color="#1F4E79", font_color="white", align="left"),
                           cells=dict(values=[tbl[c] for c in tbl.columns], align="left", fill_color="#F4F7FB")))
    f.update_layout(title="Leaderboard", height=420); figs.append(f)
    best = res.best
    html = [f"<html><head><meta charset='utf-8'><title>Precision RAG dashboard</title><style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#fafbfd;color:#222}}"
            ".kpi{display:inline-block;background:#EEF3F9;border:1px solid #c9d5e3;padding:10px 18px;margin:4px;border-radius:8px}.kpi b{display:block;font-size:20px;color:#1F4E79}"
            "pre{background:#f1f3f6;padding:12px;border-radius:6px;white-space:pre-wrap}</style></head><body><h1>Precision RAG — prompt arena dashboard</h1>"
            f"<p>LLM backend: <b>{res.llm}</b> · task: {res.description}</p>"
            f"<div class='kpi'><b>{best.name}</b>best prompt</div><div class='kpi'><b>{r.iloc[0]['elo']:.0f}</b>best ELO</div>"
            f"<div class='kpi'><b>{len(res.cases)}</b>test cases</div><div class='kpi'><b>{len(res.tournament.battles)}</b>battles</div>"
            f"<div class='kpi'><b>{res.retrieval['context_recall']:.2f}</b>context recall</div>"
            f"<h3>Winning prompt</h3><pre>{best.text}</pre>"]
    for i, fig in enumerate(figs):
        html.append(fig.to_html(full_html=False, include_plotlyjs=(True if i == 0 else False)))
    html.append("</body></html>")
    Path(path).write_text("\n".join(html), encoding="utf-8")
    return Path(path)
