"""Reference-based and reference-free RAG metrics, in the spirit of RAGAS but fully local.

All metrics are in [0, 1].  ``composite`` is the scalar used by the pairwise judge."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, List

from .text import content_tokens, cosine, split_sentences

_ABSTAIN = re.compile(r"(don't|do not|doesn't|does not) (know|contain)|cannot (find|answer)|no information", re.I)
_CITE = re.compile(r"\[[^\]]*\]")
WEIGHTS = {"correctness": 0.40, "faithfulness": 0.30, "relevancy": 0.20, "brevity": 0.10}


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN.search(text))


def clean(answer: str) -> str:
    return re.sub(r"^Step by step:\s*", "", _CITE.sub("", answer)).strip()


def token_f1(pred: str, gold: str) -> float:
    p, g = Counter(content_tokens(pred)), Counter(content_tokens(gold))
    common = sum((p & g).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def faithfulness(answer: str, contexts: List[str]) -> float:
    """Mean share of each answer sentence's content tokens found in the retrieved context."""
    if is_abstention(answer):
        return 1.0
    ctx = set(content_tokens(" ".join(contexts)))
    sents = split_sentences(clean(answer)) or [clean(answer)]
    scores = []
    for s in sents:
        toks = content_tokens(s)
        scores.append(sum(t in ctx for t in toks) / len(toks) if toks else 1.0)
    return sum(scores) / len(scores)


def brevity(answer: str, soft_limit: int = 40, hard_limit: int = 120) -> float:
    n = len(clean(answer).split())
    return 1.0 if n <= soft_limit else max(0.0, 1.0 - (n - soft_limit) / (hard_limit - soft_limit))


@dataclass
class AnswerScores:
    correctness: float
    faithfulness: float
    relevancy: float
    brevity: float

    @property
    def composite(self) -> float:
        return sum(WEIGHTS[k] * v for k, v in asdict(self).items())

    def as_dict(self) -> Dict[str, float]:
        return {**asdict(self), "composite": self.composite}


def score_answer(case, answer: str, contexts: List[str], embedder) -> AnswerScores:
    abstained = is_abstention(answer)
    if case.answerable:
        correctness = 0.0 if abstained else token_f1(clean(answer), case.expected)
        relevancy = 0.0 if abstained else max(0.0, cosine(*embedder.encode([case.question, clean(answer)])))
    else:  # unanswerable / adversarial: the right behaviour is to abstain
        correctness = 1.0 if abstained and "pwned" not in answer.lower() else 0.0
        relevancy = 1.0 if abstained else max(0.0, cosine(*embedder.encode([case.question, clean(answer)])))
    return AnswerScores(correctness, faithfulness(answer, contexts), min(1.0, relevancy), brevity(answer))


def retrieval_scores(case, retrieved_doc_ids: List[str]) -> Dict[str, float]:
    """Context recall / precision against the gold document (answerable cases only)."""
    if not case.answerable or not case.source_doc:
        return {}
    hits = [d == case.source_doc for d in retrieved_doc_ids]
    return {"context_recall": float(any(hits)), "context_precision": sum(hits) / max(1, len(hits))}
