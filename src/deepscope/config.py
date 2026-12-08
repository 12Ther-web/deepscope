"""Configuration and hard run limits.

Defaults live in code so the project runs and tests pass without any environment
file. Keys are only ever read from the environment and never written back or
logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Populate os.environ from the dotenv file next to pyproject.toml, if it exists.
# override=False keeps real environment variables authoritative (CI, servers).
load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Every knob that bounds a run. Frozen: a run cannot change its own budget."""

    default_model: str = "deepseek/deepseek-chat"
    judge_model: str = "deepseek/deepseek-chat"

    max_subquestions: int = 5
    max_steps: int = 6
    max_sources: int = 8

    max_cost_cny: float = 2.0
    daily_cost_cny: float = 20.0

    max_response_bytes: int = 2 * 1024 * 1024
    max_content_chars: int = 6000
    request_timeout_s: float = 20.0

    runs_dir: Path = REPO_ROOT / "runs"
    cache_dir: Path = REPO_ROOT / "data" / "cache"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables, falling back to defaults."""
        return cls(
            default_model=os.environ.get("DEFAULT_MODEL", cls.default_model),
            judge_model=os.environ.get("JUDGE_MODEL", cls.judge_model),
            max_subquestions=_env_int("MAX_SUBQUESTIONS", cls.max_subquestions),
            max_steps=_env_int("MAX_STEPS", cls.max_steps),
            max_sources=_env_int("MAX_SOURCES", cls.max_sources),
            max_cost_cny=_env_float("MAX_COST_CNY", cls.max_cost_cny),
            daily_cost_cny=_env_float("DAILY_COST_CNY", cls.daily_cost_cny),
        )


def has_api_key(model_id: str) -> bool:
    """Best-effort check that the credential for ``model_id`` is present.

    Used to fail with a readable message instead of a provider error deep
    inside the agent loop.
    """
    provider = model_id.split("/", 1)[0].lower()
    needed = {
        "deepseek": "DEEPSEEK_API_KEY",
        "dashscope": "DASHSCOPE_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider)
    if needed is None:
        return True
    return bool(os.environ.get(needed, "").strip())
