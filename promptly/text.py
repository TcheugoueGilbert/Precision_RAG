"""Lightweight text utilities and the embedding back-ends."""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence

import numpy as np

STOPWORDS = set(
    """a an the of to in on for and or is are was were be been being it its this that
    these those with as by at from into than then so such can could should would may
    might do does did how what which who whom why when where not no nor if also about
    over under between within without you your we our they their i he she his her them
    me my there here any all each per via""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"\[(])")


def stem(word: str) -> str:
    """Very small suffix stripper (plural / -ies) — enough for lexical matching."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    return [stem(w) for w in _WORD.findall(text.lower())]


def content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


class TfidfEmbedder:
    """Offline embedder (TF-IDF, uni+bi-grams, L2-normalised). Deterministic, needs no
    API key and is surprisingly strong on small enterprise corpora."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(
            tokenizer=content_tokens, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        self._vec.fit(list(texts))
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        return self._vec.transform(list(texts)).toarray().astype(np.float32)


class OpenAIEmbedder:
    """Dense embeddings through any OpenAI-compatible endpoint."""

    name = "openai"

    def __init__(self, model: str, base_url: str = "") -> None:
        from openai import OpenAI  # imported lazily: optional dependency

        self._client = OpenAI(base_url=base_url or None)
        self._model = model

    def fit(self, texts: Sequence[str]) -> "OpenAIEmbedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out: List[List[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), 96):
            resp = self._client.embeddings.create(model=self._model, input=texts[i : i + 96])
            out.extend(d.embedding for d in resp.data)
        arr = np.asarray(out, dtype=np.float32)
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)


def get_embedder(settings) -> "TfidfEmbedder | OpenAIEmbedder":
    if settings.embedding_backend == "openai":
        return OpenAIEmbedder(settings.openai_embedding_model, settings.openai_base_url)
    return TfidfEmbedder()


def unique(seq: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
