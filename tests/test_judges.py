"""Unit tests for judge prompt parsing with a mocked LLMBackend."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ragcheck.backends import LLMBackend, parse_json_response, strip_json_fences
from ragcheck import judges
from ragcheck.models import RetrievedChunk


class MockBackend(LLMBackend):
    """Returns queued responses; records prompts for assertions."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(model="mock", temperature=0.0, max_retries=1)
        self._responses = list(responses)
        self.prompts: list[str] = []

    def _complete_once(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise RuntimeError("MockBackend: no responses left")
        return self._responses.pop(0)


class FlakyJsonBackend(LLMBackend):
    """First complete returns bad JSON; second returns valid JSON."""

    def __init__(self, good: dict[str, Any]) -> None:
        super().__init__(model="mock", temperature=0.0, max_retries=1)
        self._good = good
        self.calls = 0

    def _complete_once(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return "NOT JSON at all — sorry"
        return json.dumps(self._good)


def test_strip_json_fences() -> None:
    raw = '```json\n{"a": 1}\n```'
    assert strip_json_fences(raw) == '{"a": 1}'
    assert parse_json_response(raw) == {"a": 1}


def test_extract_claims_parses_fenced_json() -> None:
    backend = MockBackend(
        ['```json\n{"claims": ["Claim one.", "Claim two."]}\n```']
    )
    claims = judges.extract_claims(backend, "Claim one. Claim two.")
    assert claims == ["Claim one.", "Claim two."]
    assert "ONLY valid JSON" in backend.prompts[0]
    assert "atomic" in backend.prompts[0].lower()


def test_judge_claim_support_conservative_prompt() -> None:
    backend = MockBackend(
        [
            json.dumps(
                {
                    "supported": False,
                    "reasoning": "Not stated in context",
                    "supporting_chunk_ids": [],
                }
            )
        ]
    )
    chunks = [RetrievedChunk("c1", "Store at -20C.", "SOP")]
    verdict = judges.judge_claim_support(
        backend, "Store at room temperature.", chunks
    )
    assert verdict.supported is False
    assert "conservative" in backend.prompts[0].lower() or "clearly" in backend.prompts[0].lower()
    assert "[c1]" in backend.prompts[0]


def test_judge_chunk_relevance() -> None:
    backend = MockBackend(
        [json.dumps({"relevant": True, "reasoning": "On topic"})]
    )
    ok = judges.judge_chunk_relevance(
        backend,
        "storage temperature?",
        RetrievedChunk("c1", "Store XR-7 at -20C.", "SOP"),
    )
    assert ok is True


def test_judge_citation_accuracy() -> None:
    backend = MockBackend(
        [json.dumps({"accurate": False, "reasoning": "Wrong section"})]
    )
    ok = judges.judge_citation_accuracy(
        backend,
        "Primary endpoint is HbA1c at Week 24.",
        [RetrievedChunk("c8", "Subjects must be 18-75 years old.", "Protocol")],
    )
    assert ok is False


def test_complete_json_retries_on_malformed() -> None:
    backend = FlakyJsonBackend({"claims": ["Only claim."]})
    data = backend.complete_json('Return {"claims": [...]}')
    assert data == {"claims": ["Only claim."]}
    assert backend.calls == 2


def test_temperature_defaults_to_zero() -> None:
    backend = MockBackend([json.dumps({"claims": []})])
    assert backend.temperature == 0.0
