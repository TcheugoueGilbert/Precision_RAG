"""REST service. Run: ``uvicorn promptly.api:app --port 8000`` — docs at /docs."""
from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .config import DEFAULT_DESCRIPTION, DEFAULT_SCENARIOS, Settings
from .evaldata import generate_rag_cases, generate_task_cases, merge_cases
from .generation import generate_prompts
from .pipeline import build_rag, run_pipeline

app = FastAPI(title="PromptlyTech Precision RAG", version=__version__,
              description="Automatic prompt generation, evaluation-data generation and prompt ranking for RAG.")
_settings = Settings()
_state: Dict[str, object] = {}


class Scenario(BaseModel):
    input: str
    expected: str


class TaskIn(BaseModel):
    description: str = Field(DEFAULT_DESCRIPTION, min_length=10)
    scenarios: List[Scenario] = [Scenario(**s) for s in DEFAULT_SCENARIOS]


class GenerateIn(TaskIn):
    n: int = Field(10, ge=1, le=40)


class EvalDataIn(TaskIn):
    n_factual: int = Field(12, ge=0, le=60)
    n_unanswerable: int = Field(3, ge=0, le=6)
    n_adversarial: int = Field(2, ge=0, le=2)


class RankIn(TaskIn):
    n_candidates: int = Field(10, ge=2, le=40)
    n_battles: int = Field(400, ge=10, le=5000)


class AskIn(BaseModel):
    question: str = Field(..., min_length=3)
    prompt: Optional[str] = None


def _sc(items: List[Scenario]) -> List[Dict[str, str]]:
    return [s.model_dump() for s in items]


def _rag():
    if "rag" not in _state:
        _state["llm"], _state["corpus"], _state["rag"], _state["router"] = build_rag(_settings)
    return _state


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "llm_backend": _settings.llm_backend}


@app.post("/v1/prompts/generate")
def generate(body: GenerateIn):
    s = _rag()
    cands = generate_prompts(body.description, _sc(body.scenarios), s["router"], body.n, _settings.min_alignment, _settings.seed, s["llm"])
    return {"count": len(cands), "candidates": [c.to_dict() for c in cands]}


@app.post("/v1/evaluation-data")
def evaluation_data(body: EvalDataIn):
    s = _rag()
    cases = merge_cases(generate_task_cases(body.description, _sc(body.scenarios), 1, _settings.seed, s["corpus"]),
                        generate_rag_cases(s["corpus"], body.n_factual, body.n_unanswerable, body.n_adversarial, _settings.seed, s["llm"]))
    return {"count": len(cases), "cases": [c.to_dict() for c in cases]}


@app.post("/v1/rank")
def rank(body: RankIn):
    res = run_pipeline(_settings, body.description, _sc(body.scenarios), body.n_candidates, body.n_battles)
    _state["last"] = res
    return {"llm": res.llm, "best_prompt": res.best.to_dict(), "retrieval": res.retrieval,
            "ranking": res.ranking.round(4).to_dict("records"), "agreement": res.agreement.round(3).to_dict()}


@app.post("/v1/ask")
def ask(body: AskIn):
    s = _rag()
    prompt = body.prompt or (_state["last"].best.text if "last" in _state else None)  # type: ignore[union-attr]
    if prompt is None:
        raise HTTPException(400, "No prompt supplied and no ranking has been run yet.")
    r = s["rag"].answer(prompt, body.question)
    return {"answer": r.answer, "sources": [{"id": c.id, "title": c.title, "text": c.text} for c in r.chunks]}
