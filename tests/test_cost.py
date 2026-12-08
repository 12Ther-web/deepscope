"""Tests for the price table and cost estimation.

These are the numbers that end up in the README, so they are pinned exactly.
"""

from __future__ import annotations

import pytest

from deepscope.models import (
    PRICES,
    UnknownModelError,
    estimate_cost_cny,
    price_for,
)

DS = "deepseek/deepseek-chat"


def test_known_model_has_price() -> None:
    assert price_for(DS) is PRICES[DS]


def test_unknown_model_fails_loudly() -> None:
    with pytest.raises(UnknownModelError):
        price_for("nobody/free-model")


def test_cost_of_one_million_each_way() -> None:
    # 1M input at 2.0 + 1M output at 8.0
    assert estimate_cost_cny(DS, 1_000_000, 1_000_000) == pytest.approx(10.0)


def test_cached_tokens_are_cheaper() -> None:
    # Half the prompt cached: 0.5M*2.0 + 0.5M*0.5 per million
    assert estimate_cost_cny(DS, 1_000_000, 0, cached_tokens=500_000) == pytest.approx(1.25)


def test_zero_tokens_cost_nothing() -> None:
    assert estimate_cost_cny(DS, 0, 0) == 0.0


def test_realistic_report_call() -> None:
    # ~8k prompt, ~1.5k completion: well under one fen.
    cost = estimate_cost_cny(DS, 8_000, 1_500)
    assert cost == pytest.approx(0.028)


def test_negative_tokens_rejected() -> None:
    with pytest.raises(ValueError):
        estimate_cost_cny(DS, -1, 10)


def test_cached_more_than_prompt_rejected() -> None:
    with pytest.raises(ValueError):
        estimate_cost_cny(DS, 100, 10, cached_tokens=200)
