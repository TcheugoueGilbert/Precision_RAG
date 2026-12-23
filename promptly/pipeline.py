"""End-to-end orchestration: generate -> create evaluation data -> answer -> battle -> rank."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_DESCRIPTION, DEFAULT_SCENARIOS, Settings
from .evaldata import CATEGORIES, TestCase, generate_rag_cases, generate_task_cases, merge_cases
from .generation import PromptCandidate, generate_prompts
from .library import PromptRouter, load_library
from .llm import get_llm
from .metrics import retrieval_scores, score_answer
from .rag import RAGPipeline, load_corpus
from .ranking import (Tournament, bayesian_scores, bootstrap_elo, bradley_terry, kendall, rank_of, run_tournament)
from .text import get_embedder


@dataclass
class PipelineResult:
    description: str
    scenarios: List[Dict[str, str]]
    settings: Dict[str, object]
    llm: str
    candidates: List[PromptCandidate]
    cases: List[TestCase]
    score_matrix: pd.DataFrame        # rows = prompts, cols = case ids (composite score)
    metric_means: pd.DataFrame        # rows = prompts, cols = correctness/faithfulness/...
    category_scores: pd.DataFrame     # rows = prompts, cols = case categories
    retrieval: Dict[str, float]
    ranking: pd.DataFrame
    agreement: pd.DataFrame
    tournament: Tournament
    samples: List[Dict[str, str]] = field(default_factory=list)

    @property
    def best(self) -> PromptCandidate:
        best_id = self.ranking.iloc[0]["id"]
        return next(c for c in self.candidates if c.id == best_id)


def build_rag(settings: Settings):
    llm = get_llm(settings)
    corpus = load_corpus(settings.corpus_dir)
    rag = RAGPipeline.from_settings(settings, llm, corpus)
    router = PromptRouter(load_library(settings.library_dir), get_embedder(settings))
    return llm, corpus, rag, router


def run_pipeline(settings: Optional[Settings] = None, description: str = DEFAULT_DESCRIPTION,
                 scenarios: Optional[List[Dict[str, str]]] = None, n_candidates: Optional[int] = None,
                 n_battles: Optional[int] = None, n_factual: int = 24) -> PipelineResult:
    settings = settings or Settings()
    scenarios = DEFAULT_SCENARIOS if scenarios is None else scenarios
    n_candidates = n_candidates or settings.n_candidates
    n_battles = n_battles or settings.n_battles
    llm, corpus, rag, router = build_rag(settings)

    # Task 2 — prompt candidates ------------------------------------------------
    cands = generate_prompts(description, scenarios, router, n_candidates, settings.min_alignment, settings.seed, llm)
    arena = [c for c in cands if c.aligned or c.control]      # misaligned prompts never enter the arena

    # Task 3 — evaluation data ---------------------------------------------------
    cases = merge_cases(
        generate_task_cases(description, scenarios, 1, settings.seed, corpus),
        generate_rag_cases(corpus, n_factual=n_factual, seed=settings.seed, llm=llm),
    )

    # Answer + score every (prompt, case) -----------------------------------------
    embedder = rag.store.embedder
    cache: Dict[tuple, Dict[str, float]] = {}
    answers: Dict[tuple, str] = {}

    def evaluate(pi: int, ci: int) -> Dict[str, float]:
        key = (pi, ci)
        if key not in cache:
            case = cases[ci]
            res = rag.answer(arena[pi].text, case.question)
            answers[key] = res.answer
            s = score_answer(case, res.answer, [c.text for c in res.chunks], embedder)
            cache[key] = s.as_dict()
        return cache[key]

    for pi in range(len(arena)):
        for ci in range(len(cases)):
            evaluate(pi, ci)

    ids = [c.id for c in arena]
    case_ids = [c.id for c in cases]
    M = pd.DataFrame([[cache[(p, c)]["composite"] for c in range(len(cases))] for p in range(len(arena))], index=ids, columns=case_ids)
    metric_means = pd.DataFrame(
        [{m: np.mean([cache[(p, c)][m] for c in range(len(cases))]) for m in ("correctness", "faithfulness", "relevancy", "brevity", "composite")}
         for p in range(len(arena))], index=ids)
    cats = [c.category for c in cases]
    category_scores = pd.DataFrame(
        {cat: M.loc[:, [i for i, c in zip(case_ids, cats) if c == cat]].mean(axis=1) for cat in CATEGORIES if cat in cats})

    # Retrieval quality (prompt independent) ---------------------------------------
    rec, prec = [], []
    for case in cases:
        r = retrieval_scores(case, [c.doc_id for c in rag.retrieve(case.question)])
        if r:
            rec.append(r["context_recall"]); prec.append(r["context_precision"])
    retrieval = {"context_recall": float(np.mean(rec)) if rec else 0.0, "context_precision": float(np.mean(prec)) if prec else 0.0, "n_cases": len(rec)}

    # Task 4 — Monte Carlo matchmaking + ELO ----------------------------------------
    t = run_tournament(len(arena), len(cases), lambda p, c: cache[(p, c)]["composite"], n_battles, settings.elo_k, settings.tie_epsilon, settings.seed)
    mean, lo, hi = bootstrap_elo(t.battles, len(arena), settings.elo_k, 200, settings.seed)
    bt = bradley_terry(t.wins)
    bmean, blow = bayesian_scores(t.wins, t.games)
    games = t.games.sum(1)
    df = pd.DataFrame({
        "id": ids, "name": [c.name for c in arena], "elo": mean, "elo_online": t.elo, "elo_ci_low": lo, "elo_ci_high": hi,
        "bradley_terry": bt, "bayes_mean": bmean, "bayes_lower": blow,
        "win_rate": np.divide(t.wins.sum(1), games, out=np.zeros(len(arena)), where=games > 0),
        "battles": games.astype(int), "mean_score": metric_means["composite"].values,
        "alignment": [c.alignment for c in arena], "control": [c.control for c in arena],
    }).sort_values("elo", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    methods = {"elo": df["elo"], "bradley_terry": df["bradley_terry"], "bayes_lower": df["bayes_lower"], "mean_score": df["mean_score"]}
    agreement = pd.DataFrame({a: {b: kendall(va.values, vb.values) for b, vb in methods.items()} for a, va in methods.items()})

    best_idx = ids.index(df.iloc[0]["id"])
    samples = [{"prompt": arena[best_idx].name, "question": cases[c].question, "category": cases[c].category,
                "answer": answers[(best_idx, c)], "score": round(cache[(best_idx, c)]["composite"], 3)} for c in range(0, len(cases), max(1, len(cases) // 8))]

    return PipelineResult(description, scenarios, {k: (str(v) if isinstance(v, Path) else v) for k, v in settings.__dict__.items()},
                          llm.name, cands, cases, M, metric_means, category_scores, retrieval, df, agreement, t, samples)


def save_result(res: PipelineResult, out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text(json.dumps([c.to_dict() for c in res.candidates], indent=2), encoding="utf-8")
    (out / "test_cases.json").write_text(json.dumps([c.to_dict() for c in res.cases], indent=2), encoding="utf-8")
    res.ranking.to_csv(out / "ranking.csv", index=False)
    res.score_matrix.to_csv(out / "score_matrix.csv")
    res.metric_means.to_csv(out / "metric_means.csv")
    res.category_scores.to_csv(out / "category_scores.csv")
    res.agreement.to_csv(out / "rank_agreement.csv")
    pd.DataFrame([{"a": res.score_matrix.index[b.a], "b": res.score_matrix.index[b.b], "case": res.cases[b.case].id, "outcome": b.outcome}
                  for b in res.tournament.battles]).to_csv(out / "battles.csv", index=False)
    pd.DataFrame(res.tournament.history, columns=list(res.score_matrix.index)).to_csv(out / "elo_history.csv", index_label="battle")
    pd.DataFrame(res.tournament.wins, index=res.score_matrix.index, columns=res.score_matrix.index).to_csv(out / "win_matrix.csv")
    (out / "best_prompt.txt").write_text(res.best.text + "\n", encoding="utf-8")
    (out / "sample_answers.json").write_text(json.dumps(res.samples, indent=2), encoding="utf-8")
    summary = {"llm": res.llm, "description": res.description, "retrieval": res.retrieval, "settings": res.settings,
               "best_prompt": {"id": res.best.id, "name": res.best.name}, "n_candidates": len(res.candidates),
               "n_in_arena": len(res.score_matrix), "n_cases": len(res.cases), "n_battles": len(res.tournament.battles),
               "top3": res.ranking.head(3)[["rank", "id", "name", "elo", "mean_score"]].round(3).to_dict("records")}
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out
