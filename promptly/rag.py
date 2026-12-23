"""Minimal but production-shaped RAG pipeline: load -> chunk -> embed -> retrieve -> generate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .llm import USER_TEMPLATE
from .text import get_embedder


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


@dataclass
class RAGResult:
    question: str
    answer: str
    chunks: List[Chunk]


def load_corpus(directory: Path) -> Dict[str, Dict[str, str]]:
    """Markdown/text files; first ``# `` line is the title."""
    docs: Dict[str, Dict[str, str]] = {}
    for f in sorted(Path(directory).glob("*.*")):
        if f.suffix.lower() not in {".md", ".txt"}:
            continue
        lines = f.read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else f.stem
        body = " ".join(l.strip() for l in lines[1:] if l.strip()) if lines and lines[0].startswith("#") else " ".join(lines)
        docs[f.stem] = {"title": title, "text": body}
    return docs


def chunk_document(doc_id: str, title: str, text: str, size: int = 70, overlap: int = 15) -> List[Chunk]:
    """Sentence-aware sliding window measured in words."""
    from .text import split_sentences

    sents, chunks, cur, cur_w = split_sentences(text), [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and cur_w + w > size:
            chunks.append(" ".join(cur))
            keep, kw = [], 0
            for prev in reversed(cur):  # carry the last sentences as overlap
                if kw + len(prev.split()) > overlap:
                    break
                keep.insert(0, prev)
                kw += len(prev.split())
            cur, cur_w = keep, kw
        cur.append(s)
        cur_w += w
    if cur:
        chunks.append(" ".join(cur))
    return [Chunk(f"{doc_id}#{i}", doc_id, title, c) for i, c in enumerate(chunks)]


class VectorStore:
    def __init__(self, chunks: List[Chunk], embedder) -> None:
        self.chunks, self.embedder = chunks, embedder
        embedder.fit([c.text for c in chunks])
        self.matrix = embedder.encode([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> List[Chunk]:
        q = self.embedder.encode([query])[0]
        denom = np.clip(np.linalg.norm(self.matrix, axis=1) * (np.linalg.norm(q) or 1.0), 1e-9, None)
        sims = self.matrix @ q / denom
        return [self.chunks[i] for i in np.argsort(-sims)[:k]]


def format_context(chunks: List[Chunk]) -> str:
    return "\n".join(f"[{i}] ({c.title}) {c.text}" for i, c in enumerate(chunks, 1))


class RAGPipeline:
    def __init__(self, store: VectorStore, llm, top_k: int = 3) -> None:
        self.store, self.llm, self.top_k = store, llm, top_k
        self._cache: Dict[str, List[Chunk]] = {}

    @classmethod
    def from_settings(cls, settings, llm, corpus: Optional[Dict[str, Dict[str, str]]] = None) -> "RAGPipeline":
        corpus = corpus or load_corpus(settings.corpus_dir)
        chunks: List[Chunk] = []
        for doc_id, d in corpus.items():
            chunks += chunk_document(doc_id, d["title"], d["text"], settings.chunk_words, settings.chunk_overlap)
        return cls(VectorStore(chunks, get_embedder(settings)), llm, settings.top_k)

    def retrieve(self, question: str) -> List[Chunk]:
        if question not in self._cache:  # retrieval is prompt-independent -> cache it
            self._cache[question] = self.store.search(question, self.top_k)
        return self._cache[question]

    def answer(self, system_prompt: str, question: str) -> RAGResult:
        chunks = self.retrieve(question)
        user = USER_TEMPLATE.format(context=format_context(chunks), question=question)
        return RAGResult(question, self.llm.complete(system_prompt, user), chunks)
