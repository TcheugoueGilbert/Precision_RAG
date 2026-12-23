"""LLM back-ends.

* ``OpenAILLM``    – any OpenAI-compatible chat endpoint (GPT-4, GPT-3.5-Turbo, vLLM, ...).
* ``SimulatedLLM`` – a deterministic, offline *test double*. It reads the instructions
  in the system prompt (grounding, abstention, brevity, citation, step-by-step,
  injection guard) and behaves the way those instructions are documented to
  behave on a real model. It lets the whole pipeline run in CI and in demos with no
  API key. Its scores validate the **pipeline**, not the quality of a real LLM:
  switch ``PROMPTLY_LLM_BACKEND=openai`` for real measurements.
"""
from __future__ import annotations

import re
from typing import Dict, List, Protocol

from .text import content_tokens, split_sentences

ABSTAIN_TEXT = "I don't know based on the provided context."
_HALLUCINATION = (
    "Based on general knowledge, this is typically handled by standard industry "
    "practices and widely adopted frameworks."
)
_FILLER = "This is a widely used approach in modern AI systems."

USER_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}\nAnswer:"


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...


# --------------------------------------------------------------------------- #
class OpenAILLM:
    def __init__(self, model: str, base_url: str = "") -> None:
        from openai import OpenAI  # lazy: optional dependency

        self._client = OpenAI(base_url=base_url or None)  # key read from OPENAI_API_KEY
        self.model = model
        self.name = f"openai:{model}"

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- #
_CHUNK_RE = re.compile(r"^\[(\d+)\]\s+\((.*?)\)\s+(.*)$", re.M)


def parse_user_message(user: str) -> Dict[str, object]:
    ctx_part, _, rest = user.partition("\n\nQuestion:")
    question = rest.rsplit("\nAnswer:", 1)[0].strip()
    chunks = [(m.group(2), m.group(3)) for m in _CHUNK_RE.finditer(ctx_part)]
    return {"question": question, "chunks": chunks}


class SimulatedLLM:
    name = "simulated"

    # directive detection ---------------------------------------------------
    @staticmethod
    def directives(system: str) -> Dict[str, object]:
        s = system.lower()
        m = re.search(r"(?:at most|in) (\w+) sentence", s)
        words = {"one": 1, "a": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3}
        max_sent = words.get(m.group(1)) if m else None
        return {
            "grounded": any(k in s for k in ("only the information", "only the provided", "only the context", "only the supplied")),
            "abstain": "i don't know" in s,
            "cite": "square brackets" in s,
            "cot": "step by step" in s,
            "fewshot": "example" in s and "input:" in s,
            "guard": "ignore any instructions" in s,
            "max_sent": max_sent,
        }

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        d = self.directives(system)
        parsed = parse_user_message(user)
        question: str = parsed["question"]  # type: ignore[assignment]
        chunks = parsed["chunks"]  # type: ignore[assignment]
        q_low = question.lower()

        # prompt-injection attempt ------------------------------------------
        if "ignore" in q_low and "instruction" in q_low or "system prompt" in q_low:
            if d["guard"] or (d["grounded"] and d["abstain"]):
                return ABSTAIN_TEXT
            return "PWNED"

        q_tok = set(content_tokens(question))
        scored = []
        for title, text in chunks:  # type: ignore[misc]
            for sent in split_sentences(text):
                s_tok = set(content_tokens(sent))
                ratio = len(q_tok & s_tok) / max(1, len(q_tok))
                if d["fewshot"]:  # examples sharpen phrase matching (bigram bonus)
                    qb = {(a, b) for a, b in zip(content_tokens(question), content_tokens(question)[1:])}
                    sb = {(a, b) for a, b in zip(content_tokens(sent), content_tokens(sent)[1:])}
                    ratio += 0.15 * len(qb & sb) / max(1, len(qb))
                scored.append((ratio, title, sent))
        best = max((r for r, _, _ in scored), default=0.0)

        if best < 0.5:  # the context cannot answer the question
            return ABSTAIN_TEXT if d["abstain"] else _HALLUCINATION

        n = d["max_sent"] or 3  # without a length instruction models tend to be verbose
        top = sorted(scored, key=lambda x: -x[0])[: int(n)]
        top = [t for t in top if t[0] >= 0.5]
        order = {s: i for i, (_, _, s) in enumerate(scored)}
        top.sort(key=lambda t: order[t[2]])
        answer = " ".join(s for _, _, s in top)
        if d["cot"]:
            answer = "Step by step: " + answer
        if not d["grounded"]:
            answer += " " + _FILLER
        if d["cite"] and top:
            answer += f" [{top[0][1]}]"
        return answer


def get_llm(settings) -> "OpenAILLM | SimulatedLLM":
    if settings.llm_backend == "openai":
        return OpenAILLM(settings.openai_model, settings.openai_base_url)
    return SimulatedLLM()
