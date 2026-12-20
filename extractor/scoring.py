"""Field-level scoring against gold labels, with hallucination tracking.

Each field scores 0..1. A field is a *hallucination* when the gold value is
empty (null / []) but the model filled it in, and a *miss* when gold has a
value but the model returned empty.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .schema import FIELDS

TEXT_FIELDS = {"title", "company", "location"}
EXACT_FIELDS = {"work_mode", "employment_type", "salary_currency", "salary_period", "apply_email"}
INT_FIELDS = {"experience_min_years", "experience_max_years"}
MONEY_FIELDS = {"salary_min", "salary_max"}

_SKILL_ALIASES = {
    "rest api": "rest", "rest apis": "rest", "restful apis": "rest",
    "postgres": "postgresql", "k8s": "kubernetes", "golang": "go",
    "sklearn": "scikit-learn", "nodejs": "node.js", "node": "node.js",
    "openai": "openai api", "claude": "claude api", "gemini": "gemini api",
    "ci cd": "ci/cd", "aws lambda": "aws lambda",
}


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#.]+", s.lower()))


def _empty(v: Any) -> bool:
    return v is None or v == "" or v == []


def norm_skill(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower().replace("-", " ").replace("_", " "))
    s = s.replace("scikit learn", "scikit-learn")
    return _SKILL_ALIASES.get(s, s)


def text_match(pred: str, gold: str) -> float:
    a, b = _tokens(pred), _tokens(gold)
    if not a or not b:
        return 0.0
    if a <= b or b <= a:  # "Engineer" vs "Software Engineer", "Bengaluru" vs "Bengaluru, KA"
        return 1.0
    return 1.0 if len(a & b) / len(a | b) >= 0.6 else 0.0


def skills_f1(pred: list[str], gold: list[str]) -> float:
    p, g = {norm_skill(x) for x in pred}, {norm_skill(x) for x in gold}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(g)
    return 2 * precision * recall / (precision + recall)


def score_field(name: str, pred: Any, gold: Any) -> float:
    if name == "skills":
        return skills_f1(pred or [], gold or [])
    if _empty(gold) or _empty(pred):
        return 1.0 if _empty(gold) and _empty(pred) else 0.0
    if name in TEXT_FIELDS:
        return text_match(str(pred), str(gold))
    if name in EXACT_FIELDS:
        return 1.0 if str(pred).strip().lower() == str(gold).strip().lower() else 0.0
    if name in INT_FIELDS:
        try:
            return 1.0 if int(pred) == int(gold) else 0.0
        except (TypeError, ValueError):
            return 0.0
    if name in MONEY_FIELDS:
        try:
            return 1.0 if abs(float(pred) - float(gold)) <= 0.01 * abs(float(gold)) else 0.0
        except (TypeError, ValueError):
            return 0.0
    raise KeyError(name)


@dataclass
class DocScore:
    field_scores: dict[str, float] = field(default_factory=dict)
    hallucinated: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    empty_gold_fields: int = 0

    @property
    def accuracy(self) -> float:
        return sum(self.field_scores.values()) / len(self.field_scores)


def score_doc(pred: Optional[dict[str, Any]], gold: dict[str, Any]) -> DocScore:
    out = DocScore()
    pred = pred or {}
    for name in FIELDS:
        p, g = pred.get(name), gold.get(name)
        out.field_scores[name] = score_field(name, p, g) if pred else 0.0
        if _empty(g):
            out.empty_gold_fields += 1
            if pred and not _empty(p):
                out.hallucinated.append(name)
        elif pred and _empty(p):
            out.missed.append(name)
    return out
