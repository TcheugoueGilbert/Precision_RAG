<div align="center">

# 🎯 Precision RAG — Prompt Tuning for Enterprise-Grade RAG Systems

**Automatic prompt generation · automatic evaluation data · Monte Carlo + ELO prompt ranking**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![tests](https://img.shields.io/badge/tests-19%20passing-brightgreen) ![license](https://img.shields.io/badge/license-MIT-lightgrey) ![llm](https://img.shields.io/badge/LLM-offline%20simulator%20%7C%20OpenAI--compatible-orange)

*10 Academy Cohort B — Weekly Challenge, Week 7 · PromptlyTech*

![Dashboard](docs/figures/dashboard.png)

</div>

---

## Why this project exists

Retrieval-augmented generation (RAG) only works as well as the **prompt** that tells the model how to use the retrieved context. Small wording changes decide whether a system answers faithfully, admits ignorance, or follows a prompt-injection. Hand-tuning prompts does not scale, and nobody can tell *which* prompt is better without data.

**Precision RAG** turns prompt tuning into an engineering loop:

1. **Generate** many prompt candidates from a plain-language task description and a few scenarios.
2. **Create evaluation data** automatically (factual, scenario, paraphrase, typo, unanswerable, adversarial).
3. **Rank** the candidates in an arena: Monte Carlo matchmaking picks informative duels, an ELO rating (plus Bradley–Terry and Bayesian cross-checks) orders the winners with confidence intervals.
4. **Explore** the outcome in a dashboard, a REST API or the CLI.

## Features

| Challenge task | What is implemented | Module |
|---|---|---|
| **Task 2** Prompt generation | Semantic router over a prompt knowledge base (fabric-style patterns, importable) → block-based strategies → Monte Carlo mutations → optional APE-style LLM rewrites → **alignment score** (similarity + best-practice checklist + keyword coverage) that gates the arena | `promptly/generation.py`, `library.py` |
| **Task 3** Evaluation data | Question/answer mining from knowledge-base chunks (rule-based offline, LLM-written online), scenario variants (paraphrase, typo), unanswerable and prompt-injection cases | `promptly/evaldata.py` |
| **Task 4** Testing & ranking | Monte Carlo matchmaking, ELO, bootstrap confidence intervals, Bradley–Terry, Bayesian lower bound, Kendall-τ agreement between methods | `promptly/ranking.py` |
| **Task 5** UI | Streamlit app (5 tabs) + interactive HTML dashboard | `app/streamlit_app.py`, `promptly/report.py` |
| **Task 6** Integration & tests | One orchestrator, FastAPI service, CLI, 19 automated tests, Docker, CI | `promptly/pipeline.py`, `api.py`, `tests/` |
| Task 1 RAG foundations | Chunking → embeddings → vector store → top-k retrieval → grounded generation; RAGAS-style metrics implemented locally | `promptly/rag.py`, `metrics.py` |

## Architecture

```mermaid
flowchart LR
    U[User: description + scenarios] --> G[① Prompt generator]
    L[(Prompt library)] --> G
    G --> A[③ Arena: Monte Carlo + ELO]
    KB[(Knowledge base)] --> R[RAG pipeline]
    KB --> E[② Evaluation data]
    E --> A
    R --> M[Metrics & judge]
    A <--> M
    A --> O[Reports · API · Streamlit · Dashboard]
```

![Architecture](docs/figures/architecture.png)

## Quick start (no API key needed)

```bash
git clone <your-repo-url> precision-rag && cd precision-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m pytest -q                 # 19 tests
python -m promptly run              # full pipeline -> outputs/ (CSV, JSON, figures, dashboard.html)
streamlit run app/streamlit_app.py  # web UI  → http://localhost:8501
uvicorn promptly.api:app --port 8000   # REST API → http://localhost:8000/docs
```

Open `outputs/dashboard.html` in a browser for the interactive dashboard.

### Use your own task

```bash
python -m promptly generate -n 12 --description "Answer HR policy questions using only the handbook. Be brief."
python -m promptly run --description "..." --scenarios my_scenarios.json --candidates 16 --battles 1500
python -m promptly ask "What does faithfulness measure?"
```

`my_scenarios.json`: `[{"input": "How many leave days do I get?", "expected": "Employees get 25 days of paid leave."}]`

Point `PROMPTLY_CORPUS_DIR` at a folder of `.md` / `.txt` files (first line `# Title`) to use your own documents.

### REST API

| Method & path | Purpose |
|---|---|
| `GET /health` | liveness |
| `POST /v1/prompts/generate` | candidates + alignment scores |
| `POST /v1/evaluation-data` | generated test cases |
| `POST /v1/rank` | full pipeline, returns the leaderboard |
| `POST /v1/ask` | question answered with a given or the winning prompt |

```bash
curl -s localhost:8000/v1/rank -H 'content-type: application/json' -d '{"n_candidates":10,"n_battles":400}' | jq '.best_prompt.name'
```

## Using a real LLM (GPT-4, GPT-3.5-Turbo, gpt-4o, vLLM …)

```bash
pip install openai
export OPENAI_API_KEY=...                       # never commit keys; .env is git-ignored
export PROMPTLY_LLM_BACKEND=openai PROMPTLY_EMBEDDING_BACKEND=openai
export PROMPTLY_OPENAI_MODEL=gpt-4o-mini        # any chat model; OPENAI_BASE_URL for compatible gateways
python -m promptly run
```

In this mode the LLM also writes evaluation questions (`evaldata._llm_cases`) and APE-style prompt rewrites (`generation._llm_rewrites`), and answers every (prompt, case) pair — budget roughly `candidates × cases` calls (≈ 12 × 40 = 480 by default).

> **⚠ Read this before quoting numbers.** The default `simulated` back-end is a deterministic *test double*: it reacts to documented instruction effects (grounding, abstention, length, citation, injection guard) so the pipeline can run in CI and demos without a key. Its scores **validate the machinery, not real model quality**. Real conclusions need `PROMPTLY_LLM_BACKEND=openai`.

## Sample results (simulated back-end, seed 42, 800 battles, 38 test cases)

| Rank | Prompt strategy | ELO (95 % CI) | Bradley–Terry | Mean score | Alignment |
|---:|---|---|---:|---:|---:|
| 1 | `full_stack` | 1171 (1114–1227) | 1200 | 0.847 | 0.90 |
| 2 | `terse_grounded` | 1151 (1099–1210) | 1181 | 0.847 | 1.00 |
| 3 | `pattern_adapted` | 1083 (1044–1127) | 1101 | 0.797 | 1.00 |
| 4 | `concise_cited` | 1071 (1029–1118) | 1091 | 0.797 | 0.98 |
| … | … | … | … | … | … |
| 12 | `baseline` (control) | 668 (626–711) | 471 | 0.496 | 0.15 |

Take-aways the pipeline surfaces: (i) a grounding + abstention instruction is what makes unanswerable and adversarial cases pass; (ii) an explicit length limit raises correctness; (iii) the top two prompts are statistically indistinguishable (overlapping intervals) — the arena reports uncertainty instead of faking a winner; (iv) the three rating methods agree perfectly on the order (Kendall τ = 1.0). Full artifacts are in `outputs/`.

## Configuration

All settings are environment variables (see `.env.example`): `PROMPTLY_LLM_BACKEND`, `PROMPTLY_EMBEDDING_BACKEND`, `PROMPTLY_TOP_K`, `PROMPTLY_CHUNK_WORDS`, `PROMPTLY_N_CANDIDATES`, `PROMPTLY_MIN_ALIGNMENT`, `PROMPTLY_N_BATTLES`, `PROMPTLY_ELO_K`, `PROMPTLY_TIE_EPSILON`, `PROMPTLY_SEED`, `PROMPTLY_CORPUS_DIR`, `PROMPTLY_LIBRARY_DIR`, `PROMPTLY_OUTPUT_DIR`.

## Deployment

```bash
cp .env.example .env && docker compose up --build   # API :8000, UI :8501
```

The image is `python:3.12-slim`, runs as a non-root user and exposes a `/health` check. For production: set the OpenAI backend, mount your corpus at `/app/data/corpus`, put the API behind your gateway (authentication is intentionally not built in), and schedule `python -m promptly run` after each knowledge-base or prompt change to catch regressions. See `docs/Technical_Report.docx` for the full runbook.

## Project structure

```
precision-rag/
├── promptly/          # library: config, text, llm, library, generation, evaldata, rag, metrics, ranking, pipeline, report, api, cli
├── app/streamlit_app.py
├── data/corpus/       # 19-document sample knowledge base
├── data/prompt_library/patterns.yaml   # 14 reusable prompt patterns (+ fabric import)
├── scripts/import_fabric.py
├── notebooks/rag_example_reference_sanitized.ipynb   # provided Pinecone/LangChain reference, secrets removed
├── tests/             # 19 tests (unit, integration, API)
├── outputs/           # last run: ranking.csv, dashboard.html, figures/ …
├── docs/              # Technical_Report.docx, User_Guide.docx, blog_post.md, figures/
├── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
```

## Extending

* **Real vector DB** – implement `search()` on a class wrapping Pinecone / Chroma / FAISS and pass it to `RAGPipeline`.
* **More rating systems** – add a function next to `bradley_terry` (TrueSkill / Glicko plug in the same `Battle` log).
* **LLM judge** – replace `ranking.judge` with a call to a strong model; swap answer order and average to remove position bias.
* **fabric patterns** – `git clone --depth 1 https://github.com/danielmiessler/fabric && python scripts/import_fabric.py fabric/<patterns-dir>`.

## Known limitations

* Offline metrics are lexical (token overlap, TF-IDF cosine). They are fast and reproducible but weaker than LLM-judged RAGAS metrics; use the OpenAI back-end for decisive comparisons.
* The sample knowledge base is small (19 documents) and the factual questions are template-generated — good for regression tests, not a benchmark.
* Alignment is a heuristic gate, not proof of quality (see `docs/figures/alignment_vs_quality.png`).


## References

Lilian Weng, *Prompt Engineering* · Zhou et al., *Large Language Models Are Human-Level Prompt Engineers* (APE) · Shin et al., *AutoPrompt* · Herbrich et al., *TrueSkill* · Es et al., *RAGAs* · danielmiessler/fabric · aurelio-labs/semantic-router.

## License

MIT — see `LICENSE`.
