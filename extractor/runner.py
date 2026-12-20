"""Run every (model x prompt variant x document) combination and log raw results."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from . import prompts
from .parsing import parse
from .pricing import cost_usd
from .providers import Provider
from .scoring import score_doc


@dataclass
class Record:
    model: str
    prompt: str
    doc_id: str
    ok: bool
    json_valid: bool
    schema_valid: bool
    accuracy: float
    field_scores: dict[str, float]
    hallucinated: list[str]
    missed: list[str]
    empty_gold_fields: int
    latency_s: Optional[float]
    input_tokens: int
    output_tokens: int
    cost_usd: Optional[float]
    error: Optional[str]
    raw: str
    pred: Optional[dict[str, Any]]


def load_docs(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract(provider: Provider, variant: str, text: str, retries: int = 3, backoff_s: float = 5.0):
    """One extraction call with simple retry on transient API errors."""
    p = prompts.build(variant, text)
    for attempt in range(retries + 1):
        try:
            return provider.complete(p.system, p.user), None
        except Exception as e:  # provider SDKs raise different error types
            if attempt == retries:
                return None, f"{type(e).__name__}: {e}"
            time.sleep(backoff_s * (2**attempt))


def run_one(provider: Provider, variant: str, doc: dict[str, Any]) -> Record:
    comp, err = extract(provider, variant, doc["text"])
    if comp is None:
        s = score_doc(None, doc["gold"])
        return Record(provider.name, variant, doc["id"], False, False, False, 0.0, s.field_scores,
                      [], [], s.empty_gold_fields, None, 0, 0, None, err, "", None)
    pr = parse(comp.text)
    s = score_doc(pr.data, doc["gold"])
    return Record(
        provider.name, variant, doc["id"], True, pr.json_valid, pr.schema_valid, s.accuracy,
        s.field_scores, s.hallucinated, s.missed, s.empty_gold_fields, comp.latency_s,
        comp.input_tokens, comp.output_tokens,
        cost_usd(provider.name, comp.input_tokens, comp.output_tokens), pr.error, comp.text, pr.data,
    )


def run_grid(
    providers: Iterable[Provider],
    variants: Iterable[str],
    docs: list[dict[str, Any]],
    out_path: Path,
    rpm: Optional[float] = None,
    on_record: Callable[[Record], None] | None = None,
) -> list[Record]:
    """Run the full grid, appending each record to a JSONL file as it completes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_gap = 60.0 / rpm if rpm else 0.0
    records: list[Record] = []
    last = 0.0
    with open(out_path, "a", encoding="utf-8") as f:
        for prov in providers:
            for variant in variants:
                for doc in docs:
                    wait = min_gap - (time.monotonic() - last)
                    if wait > 0:
                        time.sleep(wait)
                    last = time.monotonic()
                    rec = run_one(prov, variant, doc)
                    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                    f.flush()
                    records.append(rec)
                    if on_record:
                        on_record(rec)
    return records
