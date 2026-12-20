"""Aggregate raw.jsonl into a summary table, per-field accuracy and a chart."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import FIELDS


def load(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["model"], r["prompt"])].append(r)
    rows = []
    for (model, prompt), all_rs in groups.items():
        # API/infrastructure failures (rate limits, quota, timeouts) say nothing about
        # extraction quality: count them as errors, score only completed calls.
        rs = [r for r in all_rs if r["ok"]]
        if not rs:
            continue
        lat = [r["latency_s"] for r in rs if r["latency_s"] is not None]
        empty = sum(r["empty_gold_fields"] for r in rs)
        costs = [r["cost_usd"] for r in rs]
        rows.append({
            "model": model,
            "prompt": prompt,
            "n": len(rs),
            "errors": len(all_rs) - len(rs),
            "json_valid": sum(r["json_valid"] for r in rs) / len(rs),
            "schema_valid": sum(r["schema_valid"] for r in rs) / len(rs),
            "accuracy": statistics.mean(r["accuracy"] for r in rs),
            "hallucination_rate": (sum(len(r["hallucinated"]) for r in rs) / empty) if empty else 0.0,
            "p50_latency_s": statistics.median(lat) if lat else None,
            "p95_latency_s": sorted(lat)[max(0, int(round(0.95 * len(lat))) - 1)] if lat else None,
            "avg_in_tokens": statistics.mean(r["input_tokens"] for r in rs),
            "avg_out_tokens": statistics.mean(r["output_tokens"] for r in rs),
            "cost_per_1k_docs": (1000 * statistics.mean(costs)) if None not in costs else None,
        })
    rows.sort(key=lambda x: (x["model"], x["prompt"]))
    return rows


def per_field(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, float]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        if r["ok"]:
            groups[(r["model"], r["prompt"])].append(r)
    return {k: {f: statistics.mean(r["field_scores"][f] for r in rs) for f in FIELDS} for k, rs in groups.items()}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None, fmt: str = "{:.2f}") -> str:
    return "n/a" if x is None else fmt.format(x)


def to_markdown(rows: list[dict[str, Any]], fields: dict) -> str:
    out = ["## Summary", "",
           "| model | prompt | n scored | API errors | JSON valid | schema valid | field accuracy | hallucination rate | p50 latency (s) | p95 latency (s) | avg in/out tokens | cost / 1k docs |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['model']} | {r['prompt']} | {r['n']} | {r['errors']} | {_pct(r['json_valid'])} | {_pct(r['schema_valid'])} | "
            f"**{_pct(r['accuracy'])}** | {_pct(r['hallucination_rate'])} | {_num(r['p50_latency_s'])} | "
            f"{_num(r['p95_latency_s'])} | {r['avg_in_tokens']:.0f} / {r['avg_out_tokens']:.0f} | "
            f"{_num(r['cost_per_1k_docs'], '${:.3f}')} |"
        )
    out += ["", "## Accuracy by field", "", "| field | " + " | ".join(f"{m.split(':')[1]} / {p}" for m, p in fields) + " |",
            "|---|" + "---|" * len(fields)]
    for f in FIELDS:
        out.append(f"| {f} | " + " | ".join(f"{100 * v[f]:.0f}%" for v in fields.values()) + " |")
    return "\n".join(out) + "\n"


def chart(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['model'].split(':')[1]}\n{r['prompt']}" for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    specs = [("accuracy", "Field accuracy (%)", 100), ("hallucination_rate", "Hallucination rate (%)", 100),
             ("p50_latency_s", "Median latency (s)", 1)]
    for ax, (key, title, mult) in zip(axes, specs):
        vals = [(r[key] or 0) * mult for r in rows]
        bars = ax.bar(range(len(rows)), vals, color="#2e6f8e")
        ax.set_title(title)
        ax.set_xticks(range(len(rows)), labels, rotation=45, ha="right", fontsize=8)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def build(run_dir: Path) -> Path:
    records = load(run_dir / "raw.jsonl")
    rows = summarize(records)
    fields = per_field(records)
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = f"# Extraction benchmark: {run_dir.name}\n\n![results](chart.png)\n\n" + to_markdown(rows, fields)
    (run_dir / "report.md").write_text(md, encoding="utf-8")
    chart(rows, run_dir / "chart.png")
    return run_dir / "report.md"
