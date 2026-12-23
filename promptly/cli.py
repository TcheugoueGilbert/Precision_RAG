"""Command line: ``python -m promptly <command>``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_DESCRIPTION, DEFAULT_SCENARIOS, Settings


def _load_task(args):
    desc, scen = args.description or DEFAULT_DESCRIPTION, DEFAULT_SCENARIOS
    if args.scenarios:
        scen = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    return desc, scen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="promptly", description="PromptlyTech Precision RAG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in [("generate", "generate prompt candidates"), ("evaldata", "generate evaluation data"),
                      ("run", "full pipeline: generate -> evaluate -> rank -> report"), ("ask", "ask the RAG with the best prompt")]:
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--description", help="task description (defaults to the demo task)")
        p.add_argument("--scenarios", help="JSON file: [{\"input\": ..., \"expected\": ...}]")
        p.add_argument("--seed", type=int)
        if name == "generate":
            p.add_argument("-n", type=int, default=12)
        if name == "run":
            p.add_argument("--candidates", type=int); p.add_argument("--battles", type=int); p.add_argument("--out", default=None)
        if name == "ask":
            p.add_argument("question")
    args = ap.parse_args(argv)
    st = Settings()
    if args.seed is not None:
        st.seed = args.seed
    desc, scen = _load_task(args)

    if args.cmd == "generate":
        from .pipeline import build_rag
        from .generation import generate_prompts
        llm, _, _, router = build_rag(st)
        for c in generate_prompts(desc, scen, router, args.n, st.min_alignment, st.seed, llm):
            print(f"[{c.id}] {c.name:<18} alignment={c.alignment:.2f} {'OK' if c.aligned else 'MISALIGNED'}\n{c.text}\n")
    elif args.cmd == "evaldata":
        from .pipeline import build_rag
        from .evaldata import generate_rag_cases, generate_task_cases, merge_cases
        llm, corpus, _, _ = build_rag(st)
        cases = merge_cases(generate_task_cases(desc, scen, 1, st.seed, corpus), generate_rag_cases(corpus, seed=st.seed, llm=llm))
        print(json.dumps([c.to_dict() for c in cases], indent=2))
    elif args.cmd == "run":
        from .pipeline import run_pipeline, save_result
        from .report import make_dashboard_html, make_figures
        out = Path(args.out) if args.out else st.output_dir
        res = run_pipeline(st, desc, scen, args.candidates, args.battles)
        save_result(res, out)
        make_figures(res, out / "figures")
        make_dashboard_html(res, out / "dashboard.html")
        print(res.ranking[["rank", "id", "name", "elo", "mean_score", "alignment"]].round(3).to_string(index=False))
        print(f"\nbest prompt: {res.best.name} ({res.best.id})  |  LLM: {res.llm}\nartifacts written to {out}/")
    elif args.cmd == "ask":
        from .pipeline import run_pipeline
        res = run_pipeline(st, desc, scen)
        from .pipeline import build_rag
        _, _, rag, _ = build_rag(st)
        r = rag.answer(res.best.text, args.question)
        print(r.answer, "\n\nsources:", ", ".join(c.title for c in r.chunks))


if __name__ == "__main__":
    main()
