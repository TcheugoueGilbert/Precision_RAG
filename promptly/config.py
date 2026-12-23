"""Central configuration. Every value can be overridden through an environment
variable (or a local ``.env`` file) so the same code runs offline, in CI, or
against a real LLM provider."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    # --- providers -------------------------------------------------------
    llm_backend: str = _env("PROMPTLY_LLM_BACKEND", "simulated")  # simulated | openai
    embedding_backend: str = _env("PROMPTLY_EMBEDDING_BACKEND", "tfidf")  # tfidf | openai
    openai_model: str = _env("PROMPTLY_OPENAI_MODEL", "gpt-4o-mini")
    openai_embedding_model: str = _env("PROMPTLY_OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    openai_base_url: str = _env("OPENAI_BASE_URL", "")
    # --- retrieval -------------------------------------------------------
    top_k: int = int(_env("PROMPTLY_TOP_K", "3"))
    chunk_words: int = int(_env("PROMPTLY_CHUNK_WORDS", "70"))
    chunk_overlap: int = int(_env("PROMPTLY_CHUNK_OVERLAP", "15"))
    # --- generation / ranking -------------------------------------------
    n_candidates: int = int(_env("PROMPTLY_N_CANDIDATES", "12"))
    min_alignment: float = float(_env("PROMPTLY_MIN_ALIGNMENT", "0.25"))
    n_battles: int = int(_env("PROMPTLY_N_BATTLES", "800"))
    elo_k: float = float(_env("PROMPTLY_ELO_K", "24"))
    tie_epsilon: float = float(_env("PROMPTLY_TIE_EPSILON", "0.02"))
    seed: int = int(_env("PROMPTLY_SEED", "42"))
    # --- paths -----------------------------------------------------------
    corpus_dir: Path = Path(_env("PROMPTLY_CORPUS_DIR", str(ROOT / "data" / "corpus")))
    library_dir: Path = Path(_env("PROMPTLY_LIBRARY_DIR", str(ROOT / "data" / "prompt_library")))
    output_dir: Path = Path(_env("PROMPTLY_OUTPUT_DIR", str(ROOT / "outputs")))


DEFAULT_DESCRIPTION = (
    "Answer employees' questions about prompt engineering, retrieval-augmented "
    "generation and LLM evaluation using only the company knowledge base. "
    "Answers must be accurate, grounded in the documents and concise."
)

DEFAULT_SCENARIOS = [
    {
        "input": "What is retrieval-augmented generation?",
        "expected": "Retrieval-augmented generation (RAG) is a technique that supplies a "
        "language model with external documents at query time.",
    },
    {
        "input": "What does the ELO rating system do?",
        "expected": "The ELO rating system assigns each competitor a numerical rating that "
        "is updated after every match.",
    },
    {
        "input": "What does faithfulness measure?",
        "expected": "Faithfulness measures whether every claim in an answer is supported "
        "by the retrieved context.",
    },
]
