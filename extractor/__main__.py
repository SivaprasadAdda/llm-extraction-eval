"""CLI.

  python -m extractor run --model gemini:gemini-3.1-flash-lite --model gemini:gemini-3.5-flash
  python -m extractor report results/<run-dir>
  python -m extractor extract "Hiring a Python dev in Pune, 3+ yrs, 10 LPA"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import prompts, report
from .parsing import parse
from .providers import from_spec
from .runner import extract, load_docs, run_grid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="extractor", description="LLM JSON extraction + evaluation harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark models x prompt variants on the dataset")
    r.add_argument("--model", action="append", required=True, help="provider:model, repeatable")
    r.add_argument("--prompt", action="append", choices=prompts.VARIANTS, help="default: all variants")
    r.add_argument("--data", default="data/job_posts.jsonl")
    r.add_argument("--limit", type=int, help="only the first N documents")
    r.add_argument("--rpm", type=float, help="max requests per minute (free-tier rate limits)")
    r.add_argument("--out", default="results")

    rep = sub.add_parser("report", help="rebuild report.md + chart.png for a run directory")
    rep.add_argument("run_dir")

    e = sub.add_parser("extract", help="extract one posting and print the JSON")
    e.add_argument("text")
    e.add_argument("--model", default="gemini:gemini-3.1-flash-lite")
    e.add_argument("--prompt", default="few_shot_guarded", choices=prompts.VARIANTS)

    a = ap.parse_args(argv)

    if a.cmd == "run":
        docs = load_docs(a.data)[: a.limit]
        variants = a.prompt or prompts.VARIANTS
        providers = [from_spec(m) for m in a.model]
        run_dir = Path(a.out) / datetime.now().strftime("run-%Y%m%d-%H%M%S")
        total = len(providers) * len(variants) * len(docs)
        done = 0

        def progress(rec):
            nonlocal done
            done += 1
            flag = "ok " if rec.schema_valid else "ERR"
            print(f"[{done:>3}/{total}] {flag} {rec.model:<32} {rec.prompt:<17} {rec.doc_id}  acc={rec.accuracy:.2f}",
                  flush=True)

        run_grid(providers, variants, docs, run_dir / "raw.jsonl", rpm=a.rpm, on_record=progress)
        print(f"\nreport: {report.build(run_dir)}")
        return 0

    if a.cmd == "report":
        print(report.build(Path(a.run_dir)))
        return 0

    if a.cmd == "extract":
        comp, err = extract(from_spec(a.model), a.prompt, a.text)
        if comp is None:
            print(err, file=sys.stderr)
            return 1
        pr = parse(comp.text)
        print(json.dumps(pr.data, indent=2, ensure_ascii=False))
        print(f"\nschema_valid={pr.schema_valid} latency={comp.latency_s:.2f}s "
              f"tokens={comp.input_tokens}/{comp.output_tokens}", file=sys.stderr)
        return 0 if pr.schema_valid else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
