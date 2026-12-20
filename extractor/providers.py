"""LLM providers behind one tiny interface.

Every provider takes (system, user) and returns a Completion with the raw text,
latency and token usage, so the runner can compare them on equal terms.
Spec format on the CLI: "<provider>:<model>", e.g. "gemini:gemini-3.1-flash-lite".
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class Completion:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> Completion: ...


class GeminiProvider:
    """Google Gemini via the official google-genai SDK. Reads GEMINI_API_KEY."""

    def __init__(self, model: str):
        from google import genai  # imported lazily so tests don't need the SDK

        self.model = model
        self.name = f"gemini:{model}"
        self._client = genai.Client()

    def complete(self, system: str, user: str) -> Completion:
        from google.genai import types

        t0 = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",  # JSON mode
                temperature=0,
            ),
        )
        latency = time.perf_counter() - t0
        u = resp.usage_metadata
        out_tokens = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return Completion(resp.text or "", latency, u.prompt_token_count or 0, out_tokens)


class ClaudeProvider:
    """Anthropic Claude via the official anthropic SDK.

    Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.
    """

    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.model = model
        self.name = f"claude:{model}"
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> Completion:
        t0 = time.perf_counter()
        resp = self._client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},  # extraction is a simple task
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # retry on a fallback model if a request is refused
        )
        latency = time.perf_counter() - t0
        if resp.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in resp.content if b.type == "text")
        return Completion(text, latency, resp.usage.input_tokens, resp.usage.output_tokens)


class MockProvider:
    """Offline provider for tests and demos: returns a canned answer per call."""

    def __init__(self, responder: Callable[[str, str], str] | None = None, model: str = "mock"):
        self.name = f"mock:{model}"
        self._responder = responder or (lambda s, u: json.dumps({"title": "Unknown", "skills": []}))

    def complete(self, system: str, user: str) -> Completion:
        text = self._responder(system, user)
        return Completion(text, 0.001, len(system + user) // 4, len(text) // 4)


def from_spec(spec: str) -> Provider:
    provider, _, model = spec.partition(":")
    if provider == "gemini":
        return GeminiProvider(model or "gemini-3.1-flash-lite")
    if provider == "claude":
        return ClaudeProvider(model or "claude-opus-5-5")
    if provider == "mock":
        return MockProvider(model=model or "mock")
    raise ValueError(f"unknown provider in '{spec}' (use gemini:, claude: or mock:)")
