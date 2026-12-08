"""Model factory and cost accounting.

Cost is a first-class output of this project: every run reports what it spent,
and a run that would exceed its budget stops instead of finishing. That only
works if token accounting happens in one place, which is here.

The price table below is a *snapshot*. Re-check the provider's pricing page
before publishing a number in the README.
"""

from __future__ import annotations

from dataclasses import dataclass

from smolagents import LiteLLMModel


@dataclass(frozen=True)
class Price:
    """Prices in CNY per million tokens."""

    input: float
    cached_input: float
    output: float


# Snapshot taken 2026-12. Every README cost figure must be reproducible from
# this table plus a trace file; if prices move, update here and re-run pricing.
PRICES: dict[str, Price] = {
    "deepseek/deepseek-chat": Price(input=2.0, cached_input=0.5, output=8.0),
    "dashscope/qwen-plus": Price(input=0.8, cached_input=0.8, output=2.0),
    "openai/gpt-4o-mini": Price(input=1.1, cached_input=0.55, output=4.3),
}


class UnknownModelError(KeyError):
    """Raised when a model has no price entry, so cost cannot be reported."""


def price_for(model_id: str) -> Price:
    """Look up the price for ``model_id``.

    Deliberately fails loudly: silently returning zero would make the cost
    column of the evaluation table a lie.
    """
    try:
        return PRICES[model_id]
    except KeyError as exc:
        known = ", ".join(sorted(PRICES))
        raise UnknownModelError(
            f"no price for {model_id!r}; add it to models.PRICES. Known: {known}"
        ) from exc


def estimate_cost_cny(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Return the estimated cost in CNY for one call.

    ``cached_tokens`` is the part of ``prompt_tokens`` billed at the cache-hit
    rate; it must not exceed ``prompt_tokens``.
    """
    if prompt_tokens < 0 or completion_tokens < 0 or cached_tokens < 0:
        raise ValueError("token counts must be non-negative")
    if cached_tokens > prompt_tokens:
        raise ValueError(
            f"cached_tokens ({cached_tokens}) cannot exceed prompt_tokens ({prompt_tokens})"
        )

    price = price_for(model_id)
    fresh_tokens = prompt_tokens - cached_tokens
    per_token = 1 / 1_000_000
    return (
        fresh_tokens * price.input * per_token
        + cached_tokens * price.cached_input * per_token
        + completion_tokens * price.output * per_token
    )


def build_model(model_id: str, api_key: str | None = None) -> LiteLLMModel:
    """Create the chat model used by the agents.

    Credentials come from the environment unless ``api_key`` is passed
    explicitly. Nothing here logs or persists the key.

    Only ``LiteLLMModel`` is used. ``CodeAgent`` is deliberately not used
    anywhere in this project because it executes model-generated Python, and
    this agent reads untrusted web pages.
    """
    if not model_id:
        raise ValueError("model_id is required")
    kwargs = {"api_key": api_key} if api_key else {}
    return LiteLLMModel(model_id=model_id, **kwargs)
