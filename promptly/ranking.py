"""Task 4 — Prompt testing and ranking.

* ``MonteCarloMatchmaker`` – samples the next pair of prompts to fight, favouring close
  ratings (high information) and pairs that met rarely.
* ``Elo``                  – online rating updated after each battle.
* ``bootstrap_elo``        – Monte Carlo replay of the battle log (random order +
  resampling) -> confidence interval for every rating.
* ``bradley_terry``        – order-independent maximum-likelihood strengths (MM algorithm).
* ``bayesian_scores``      – Beta posterior on win probability, ranked by lower credible bound.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


@dataclass
class Battle:
    a: int
    b: int
    case: int
    outcome: float  # 1.0 = a wins, 0.0 = b wins, 0.5 = tie


class Elo:
    def __init__(self, n: int, k: float = 24.0, initial: float = 1000.0) -> None:
        self.r = np.full(n, initial, dtype=float)
        self.k = k

    @staticmethod
    def expected(ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))

    def update(self, a: int, b: int, outcome: float) -> None:
        ea = self.expected(self.r[a], self.r[b])
        self.r[a] += self.k * (outcome - ea)
        self.r[b] += self.k * ((1.0 - outcome) - (1.0 - ea))


class MonteCarloMatchmaker:
    """P(pair i,j) ∝ exp(-|r_i - r_j| / T) / (1 + n_ij): informative and balanced pairings."""

    def __init__(self, n: int, rng: random.Random, temperature: float = 150.0) -> None:
        self.n, self.rng, self.T = n, rng, temperature
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        self.count: Dict[Tuple[int, int], int] = {p: 0 for p in self.pairs}

    def pick(self, ratings: np.ndarray) -> Tuple[int, int]:
        w = [math.exp(-abs(ratings[i] - ratings[j]) / self.T) / (1 + self.count[(i, j)]) for i, j in self.pairs]
        pair = self.rng.choices(self.pairs, weights=w, k=1)[0]
        self.count[pair] += 1
        return pair if self.rng.random() < 0.5 else (pair[1], pair[0])  # randomise sides


@dataclass
class Tournament:
    n: int
    battles: List[Battle]
    history: np.ndarray            # (n_battles+1, n) rating trajectory
    elo: np.ndarray
    wins: np.ndarray               # wins[i, j] = battles i won against j (ties count 0.5)
    games: np.ndarray              # games[i, j] = battles between i and j


def judge(score_a: float, score_b: float, eps: float) -> float:
    if abs(score_a - score_b) < eps:
        return 0.5
    return 1.0 if score_a > score_b else 0.0


def run_tournament(n_prompts: int, n_cases: int, score_fn: Callable[[int, int], float], n_battles: int = 800,
                   k: float = 24.0, eps: float = 0.02, seed: int = 42) -> Tournament:
    rng = random.Random(seed)
    elo, mm = Elo(n_prompts, k), MonteCarloMatchmaker(n_prompts, rng)
    battles: List[Battle] = []
    history = [elo.r.copy()]
    wins = np.zeros((n_prompts, n_prompts))
    games = np.zeros((n_prompts, n_prompts))
    for _ in range(n_battles):
        a, b = mm.pick(elo.r)
        case = rng.randrange(n_cases)           # Monte Carlo draw of the test scenario
        outcome = judge(score_fn(a, case), score_fn(b, case), eps)
        elo.update(a, b, outcome)
        battles.append(Battle(a, b, case, outcome))
        wins[a, b] += outcome
        wins[b, a] += 1.0 - outcome
        games[a, b] += 1
        games[b, a] += 1
        history.append(elo.r.copy())
    return Tournament(n_prompts, battles, np.vstack(history), elo.r.copy(), wins, games)


def bootstrap_elo(battles: Sequence[Battle], n: int, k: float = 24.0, resamples: int = 200, seed: int = 42):
    """Monte Carlo replay of the battle log (random order, resampled with replacement).
    Returns (order-independent mean rating, 2.5 % quantile, 97.5 % quantile) per prompt."""
    rng = np.random.default_rng(seed)
    out = np.zeros((resamples, n))
    arr = list(battles)
    for r in range(resamples):
        elo = Elo(n, k)
        for idx in rng.integers(0, len(arr), len(arr)):
            b = arr[idx]
            elo.update(b.a, b.b, b.outcome)
        out[r] = elo.r
    return out.mean(0), np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0)


def bradley_terry(wins: np.ndarray, iters: int = 500, tol: float = 1e-9) -> np.ndarray:
    """Maximum-likelihood strengths via the MM algorithm; returned on an Elo-like scale."""
    n = wins.shape[0]
    p = np.ones(n)
    games = wins + wins.T
    for _ in range(iters):
        new = np.empty(n)
        for i in range(n):
            denom = sum(games[i, j] / (p[i] + p[j]) for j in range(n) if j != i and games[i, j] > 0)
            new[i] = (wins[i].sum() + 1e-3) / denom if denom > 0 else p[i]
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return 1000.0 + 400.0 * np.log10(p)


def bayesian_scores(wins: np.ndarray, games: np.ndarray, level: float = 0.05):
    """Posterior Beta(1+w, 1+l) of each prompt's per-battle win probability.
    Returns (mean, lower credible bound)."""
    w = wins.sum(1)
    g = games.sum(1)
    a, b = 1.0 + w, 1.0 + (g - w)
    return a / (a + b), stats.beta.ppf(level, a, b)


def rank_of(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values)
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.kendalltau(a, b)[0])
