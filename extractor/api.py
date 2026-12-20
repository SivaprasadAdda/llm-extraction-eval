"""FastAPI service: POST /extract turns a raw job post into validated JSON.

  uvicorn extractor.api:app --reload
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import prompts
from .parsing import parse
from .providers import Provider, from_spec
from .runner import extract
from .schema import JobPosting

app = FastAPI(title="Job Post Extraction API", version="1.0.0")


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20_000)
    prompt: str = "few_shot_guarded"


class ExtractResponse(BaseModel):
    data: JobPosting
    model: str
    latency_s: float
    input_tokens: int
    output_tokens: int


@lru_cache
def get_provider() -> Provider:
    return from_spec(os.environ.get("EXTRACTOR_MODEL", "gemini:gemini-3.1-flash-lite"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract_endpoint(req: ExtractRequest, provider: Provider = Depends(get_provider)) -> ExtractResponse:
    if req.prompt not in prompts.VARIANTS:
        raise HTTPException(422, f"prompt must be one of {prompts.VARIANTS}")
    comp, err = extract(provider, req.prompt, req.text, retries=1, backoff_s=1.0)
    if comp is None:
        raise HTTPException(502, f"LLM provider error: {err}")
    pr = parse(comp.text)
    if not pr.schema_valid:
        raise HTTPException(502, f"model output failed validation: {pr.error}")
    return ExtractResponse(data=JobPosting.model_validate(pr.data), model=provider.name,
                           latency_s=round(comp.latency_s, 3), input_tokens=comp.input_tokens,
                           output_tokens=comp.output_tokens)
