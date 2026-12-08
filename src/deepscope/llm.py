"""The only place that spends money.

Two things make this module worth its own file:

* **Every call is metered.** Tokens in, tokens out, cost in CNY, latency — all
  written to the trace before the caller sees the text. If it is not in the
  trace, it does not go in the README.
* **The budget is checked before the call, not after.** Checking afterwards
  means overspending and then noticing; checking before means the run stops one
  call early and still has a complete, honest trace.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from deepscope.models import estimate_cost_cny
from deepscope.trace import TraceWriter


class BudgetExceeded(RuntimeError):
    """Raised when a run has already spent its configured budget."""


@dataclass(frozen=True)
class Completion:
    """The result of one model call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_cny: float
    latency_s: float


class LLMClient:
    """Chat-completion client with accounting and a hard budget."""

    def __init__(
        self,
        model_id: str,
        trace: TraceWriter | None = None,
        max_cost_cny: float | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        api_key: str | None = None,
    ) -> None:
        if not model_id:
            raise ValueError("model_id is required")
        self.model_id = model_id
        self.trace = trace
        self.max_cost_cny = max_cost_cny
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key

    def _check_budget(self) -> None:
        if self.trace is None or self.max_cost_cny is None:
            return
        spent = self.trace.totals.cost_cny
        if spent >= self.max_cost_cny:
            raise BudgetExceeded(
                f"run has spent {spent:.4f} CNY, limit is {self.max_cost_cny:.2f} CNY"
            )

    def complete(
        self,
        system: str,
        user: str,
        *,
        role: str = "generic",
        json_mode: bool = False,
    ) -> Completion:
        """Run one completion and record it.

        ``role`` only labels the trace entry ("planner", "synthesizer", ...) so
        the cost of each stage can be read back later.
        """
        self._check_budget()

        import litellm

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        kwargs: dict[str, object] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        response = litellm.completion(**kwargs)
        latency_s = time.perf_counter() - started

        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cached_tokens = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
        cached_tokens = min(cached_tokens, prompt_tokens)

        cost = estimate_cost_cny(self.model_id, prompt_tokens, completion_tokens, cached_tokens)
        text = (response.choices[0].message.content or "").strip()

        if self.trace is not None:
            self.trace.emit_llm(
                role=role,
                model_id=self.model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_cny=cost,
                latency_s=latency_s,
            )

        return Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_cny=cost,
            latency_s=latency_s,
        )
