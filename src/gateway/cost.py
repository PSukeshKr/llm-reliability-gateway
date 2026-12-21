"""Model pricing table and per-request token cost accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float


# Approximate reference list prices (USD / 1M tokens) for cost-accounting demos.
MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1-nano": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
    "claude-3.5-sonnet": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "claude-3.5-haiku": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
}

DEFAULT_PRICING = ModelPricing(input_per_1m=0.50, output_per_1m=1.50)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return estimated USD cost rounded to 8 decimals for exact accounting."""
    pricing = MODEL_PRICING.get(model, DEFAULT_PRICING)
    cost = (prompt_tokens * pricing.input_per_1m + completion_tokens * pricing.output_per_1m) / 1e6
    return round(cost, 8)
