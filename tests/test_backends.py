"""Backend JSON helpers and factory tests (no live network)."""

from __future__ import annotations

import pytest

from ragcheck.backends import get_backend, parse_json_response


def test_parse_json_array() -> None:
    assert parse_json_response("[1, 2]") == [1, 2]


def test_get_backend_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("watson")


def test_anthropic_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
        get_backend("anthropic")


def test_openai_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
        get_backend("openai")


def test_ollama_default() -> None:
    b = get_backend("ollama", model="llama3.1")
    assert b.model == "llama3.1"
    assert b.temperature == 0.0
