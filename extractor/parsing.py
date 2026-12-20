"""Turn raw model text into a validated JobPosting (or a clear failure reason)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import ValidationError

from .schema import JobPosting

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class ParseResult:
    data: Optional[dict[str, Any]]  # best-effort dict (even if schema-invalid)
    json_valid: bool
    schema_valid: bool
    error: Optional[str] = None


def extract_json_text(text: str) -> str:
    """Strip markdown fences / chatter around the first {...} object."""
    text = text.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


def parse(text: str) -> ParseResult:
    try:
        obj = json.loads(extract_json_text(text))
    except json.JSONDecodeError as e:
        return ParseResult(None, False, False, f"invalid JSON: {e.msg}")
    if not isinstance(obj, dict):
        return ParseResult(None, False, False, "JSON is not an object")
    try:
        model = JobPosting.model_validate(obj)
        return ParseResult(model.model_dump(), True, True)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        return ParseResult(obj, True, False, f"schema: {loc}: {first['msg']}")
