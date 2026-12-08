"""Tests for settings and credential detection."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from deepscope.config import Settings, has_api_key


def test_defaults_match_documented_limits() -> None:
    settings = Settings()
    assert settings.max_subquestions == 5
    assert settings.max_steps == 6
    assert settings.max_sources == 8
    assert settings.max_cost_cny == 2.0
    assert settings.max_response_bytes == 2 * 1024 * 1024
    assert settings.max_content_chars == 6000


def test_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_SUBQUESTIONS", "3")
    monkeypatch.setenv("MAX_COST_CNY", "0.5")
    settings = Settings.from_env()
    assert settings.max_subquestions == 3
    assert settings.max_cost_cny == 0.5


def test_from_env_rejects_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_STEPS", "many")
    with pytest.raises(ValueError, match="MAX_STEPS"):
        Settings.from_env()


def test_settings_are_frozen() -> None:
    settings = Settings()
    with pytest.raises(FrozenInstanceError):
        settings.max_cost_cny = 999.0  # type: ignore[misc]


def test_has_api_key_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert has_api_key("deepseek/deepseek-chat") is False
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    assert has_api_key("deepseek/deepseek-chat") is True


def test_unknown_provider_is_assumed_configured() -> None:
    # We cannot know, so do not block; litellm will report a clear error.
    assert has_api_key("someprovider/model") is True
