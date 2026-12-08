"""Append-only run trace.

Every step, tool call, token count and cost is written to
``runs/<run_id>/trace.jsonl`` as it happens, not reconstructed afterwards. The
README's latency and cost table has to be reproducible from these files, so the
writer is deliberately dumb: one JSON object per line, flushed on write.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def new_run_id() -> str:
    """Sortable, collision-resistant run id: ``20261208T021530-a1b2c3``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


@dataclass
class RunTotals:
    """Rolling totals for one run, used for the budget guard."""

    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started_at

    def add_llm(self, prompt_tokens: int, completion_tokens: int, cost_cny: float) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cost_cny += cost_cny

    def as_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_cny": round(self.cost_cny, 6),
            "elapsed_s": round(self.elapsed_s, 3),
        }


class TraceWriter:
    """Write trace events for one run.

    Usage::

        with TraceWriter(runs_dir) as trace:
            trace.emit("plan", subquestions=[...])
    """

    def __init__(self, runs_dir: Path, run_id: str | None = None) -> None:
        self.run_id = run_id or new_run_id()
        self.run_dir = Path(runs_dir) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "trace.jsonl"
        self.totals = RunTotals()
        self._handle = self.path.open("a", encoding="utf-8")

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        """Append one event. Returns the record as written."""
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "kind": kind,
            **fields,
        }
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        return record

    def emit_llm(
        self,
        *,
        role: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_cny: float,
        latency_s: float,
        cached_tokens: int = 0,
    ) -> dict[str, Any]:
        """Record one model call and fold it into the running totals."""
        self.totals.add_llm(prompt_tokens, completion_tokens, cost_cny)
        return self.emit(
            "llm_call",
            role=role,
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cost_cny=round(cost_cny, 6),
            latency_s=round(latency_s, 3),
        )

    def emit_tool(
        self,
        *,
        tool: str,
        ok: bool,
        latency_s: float,
        error: str | None = None,
        **payload: Any,
    ) -> dict[str, Any]:
        """Record one tool call. Never pass page bodies or credentials here."""
        self.totals.tool_calls += 1
        return self.emit(
            "tool_call",
            tool=tool,
            ok=ok,
            latency_s=round(latency_s, 3),
            error=error,
            **payload,
        )

    def close(self) -> None:
        """Write the summary line and close the file."""
        self.emit("run_summary", **self.totals.as_dict())
        self._handle.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
