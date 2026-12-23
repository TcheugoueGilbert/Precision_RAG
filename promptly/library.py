"""Prompt knowledge base + semantic router (Task 2: RAG on prompt knowledge)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import yaml

from .text import TfidfEmbedder


@dataclass
class Pattern:
    id: str
    name: str
    description: str
    system: str
    utterances: List[str] = field(default_factory=list)

    @property
    def doc(self) -> str:
        return " ".join([self.name, self.description, *self.utterances])


def load_library(directory: Path) -> List[Pattern]:
    """Load every ``*.yaml`` file (``patterns:`` list) and every fabric-style
    ``<pattern>/system.md`` folder found in ``directory``."""
    patterns: List[Pattern] = []
    for f in sorted(Path(directory).glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for p in data.get("patterns", []):
            patterns.append(Pattern(p["id"], p["name"], p.get("description", ""), p["system"], p.get("utterances", [])))
    for d in sorted(p for p in Path(directory).iterdir() if p.is_dir()):
        sysmd = d / "system.md"
        if sysmd.exists():
            text = sysmd.read_text(encoding="utf-8").strip()
            patterns.append(Pattern(d.name, d.name.replace("_", " ").title(), text.splitlines()[0][:160], text))
    return patterns


class PromptRouter:
    """Embeds each pattern once, then routes a free-text request to the closest
    patterns by cosine similarity. A threshold lets it answer "no route"."""

    def __init__(self, patterns: List[Pattern], embedder: Optional[object] = None, threshold: float = 0.05):
        self.patterns = patterns
        self.embedder = embedder or TfidfEmbedder()
        self.threshold = threshold
        self.embedder.fit([p.doc for p in patterns])
        self._matrix = self.embedder.encode([p.doc for p in patterns])

    def route(self, query: str, top_n: int = 3) -> List[Tuple[Pattern, float]]:
        q = self.embedder.encode([query])[0]
        sims = self._matrix @ q / np.clip(np.linalg.norm(self._matrix, axis=1) * (np.linalg.norm(q) or 1), 1e-9, None)
        order = np.argsort(-sims)[:top_n]
        return [(self.patterns[i], float(sims[i])) for i in order if sims[i] >= self.threshold]
