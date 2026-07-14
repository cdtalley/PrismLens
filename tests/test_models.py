"""Unit tests for model serialization."""

from __future__ import annotations

import pytest

from ragcheck.models import (
    CaseResult,
    ClaimVerdict,
    EvalCase,
    RetrievedChunk,
)


def test_retrieved_chunk_roundtrip() -> None:
    chunk = RetrievedChunk(chunk_id="c1", text="hello", source="SOP.pdf p.1")
    restored = RetrievedChunk.from_dict(chunk.to_dict())
    assert restored == chunk


def test_retrieved_chunk_requires_fields() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        RetrievedChunk.from_dict({"text": "x"})


def test_eval_case_roundtrip() -> None:
    case = EvalCase(
        case_id="q1",
        query="temp?",
        retrieved_chunks=[
            RetrievedChunk(chunk_id="c1", text="store at -20C", source="s")
        ],
        generated_answer="Store at -20C.",
        cited_chunk_ids=["c1"],
    )
    restored = EvalCase.from_dict(case.to_dict())
    assert restored == case
    assert restored.chunk_by_id()["c1"].text == "store at -20C"


def test_eval_case_missing_fields() -> None:
    with pytest.raises(ValueError, match="missing required"):
        EvalCase.from_dict({"case_id": "x"})


def test_claim_verdict_roundtrip() -> None:
    v = ClaimVerdict(
        claim="A",
        supported=False,
        reasoning="not in context",
        supporting_chunk_ids=[],
    )
    assert ClaimVerdict.from_dict(v.to_dict()) == v


def test_case_result_roundtrip_and_unsupported() -> None:
    result = CaseResult(
        case_id="q1",
        query="q",
        claims=[
            ClaimVerdict("ok claim", True, "supported", ["c1"]),
            ClaimVerdict("bad claim", False, "missing", []),
        ],
        hallucination_rate=0.5,
        retrieval_precision=1.0,
        citation_accuracy=None,
    )
    restored = CaseResult.from_dict(result.to_dict())
    assert restored == result
    assert len(restored.unsupported_claims) == 1
    assert restored.unsupported_claims[0].claim == "bad claim"
