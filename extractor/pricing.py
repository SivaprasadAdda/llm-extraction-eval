"""USD price per 1M tokens (input, output). Check the providers' pricing pages
before quoting costs: prices change. Unknown models report cost as n/a."""
from __future__ import annotations

from typing import Optional

PRICES: dict[str, tuple[float, float]] = {
    # Add Gemini prices from https://ai.google.dev/pricing, e.g.
    # "gemini:gemini-3.1-flash-lite": (input_price, output_price),
    "claude:claude-opus-5-5": (4.00, 20.00),
    "claude:claude-sonnet-5-5": (2.00, 10.00),
    "claude:claude-haiku-5-5": (0.10, 0.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000
