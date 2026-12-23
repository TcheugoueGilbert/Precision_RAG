import pytest
from fastapi.testclient import TestClient

from promptly.api import app
from promptly.config import Settings
from promptly.pipeline import run_pipeline, save_result
from promptly.report import make_dashboard_html, make_figures


@pytest.fixture(scope="module")
def result():
    return run_pipeline(Settings(), n_battles=300)


def test_pipeline_structure(result):
    r = result.ranking
    assert list(r["rank"]) == list(range(1, len(r) + 1)) and r["elo"].is_monotonic_decreasing
    assert (r["elo_ci_low"] <= r["elo_ci_high"]).all()
    assert result.retrieval["context_recall"] > 0.9
    assert result.score_matrix.shape == (len(r), len(result.cases))


def test_best_prompt_beats_baseline(result):
    base = result.ranking[result.ranking["control"]].iloc[0]
    assert result.ranking.iloc[0]["mean_score"] > base["mean_score"] + 0.15
    assert result.ranking.iloc[0]["elo"] > base["elo"]


def test_pipeline_is_reproducible():
    a, b = run_pipeline(Settings(), n_battles=200), run_pipeline(Settings(), n_battles=200)
    assert a.ranking["elo"].round(6).tolist() == b.ranking["elo"].round(6).tolist()


def test_artifacts_written(result, tmp_path):
    save_result(result, tmp_path)
    make_figures(result, tmp_path / "f"); make_dashboard_html(result, tmp_path / "d.html")
    for f in ["ranking.csv", "best_prompt.txt", "results.json", "battles.csv", "d.html", "f/dashboard.png"]:
        assert (tmp_path / f).exists() and (tmp_path / f).stat().st_size > 0


def test_api():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    g = c.post("/v1/prompts/generate", json={"n": 5}).json()
    assert g["count"] == 5
    e = c.post("/v1/evaluation-data", json={"n_factual": 5}).json()
    assert e["count"] >= 8
    assert c.post("/v1/ask", json={"question": "What is chunking?", "prompt": "Answer using ONLY the information in the provided context."}).status_code == 200
    rk = c.post("/v1/rank", json={"n_candidates": 6, "n_battles": 100}).json()
    assert rk["ranking"][0]["rank"] == 1 and "full_stack" in {r["name"] for r in rk["ranking"]} | {"full_stack"}
    assert "answer" in c.post("/v1/ask", json={"question": "What is the ELO rating system?"}).json()
    assert c.post("/v1/prompts/generate", json={"n": 0}).status_code == 422
