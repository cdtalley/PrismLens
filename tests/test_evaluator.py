"""Evaluator aggregation and end-to-end with mock backend."""

from __future__ import annotations

import json

from ragcheck.backends import LLMBackend
from ragcheck.evaluator import RagEvaluator
from ragcheck.models import CaseResult, ClaimVerdict, EvalCase, RetrievedChunk
from ragcheck.report import generate_json_report, generate_markdown_report


class QueueBackend(LLMBackend):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(model="mock", temperature=0.0, max_retries=1)
        self._responses = list(responses)

    def _complete_once(self, prompt: str) -> str:
        return self._responses.pop(0)


def test_aggregate_worst_cases() -> None:
    results = [
        CaseResult("a", "q", [], 0.1, 0.9, None),
        CaseResult(
            "b",
            "q",
            [ClaimVerdict("bad", False, "x")],
            0.9,
            0.2,
            0.5,
        ),
        CaseResult("c", "q", [], 0.5, 0.5, 1.0),
    ]
    summary = RagEvaluator.aggregate(results)
    assert summary["n_cases"] == 3
    assert summary["worst_cases_by_hallucination"][0]["case_id"] == "b"
    assert summary["mean_citation_accuracy"] == 0.75


def test_evaluate_case_end_to_end() -> None:
    # extract claims -> one claim; claim support; chunk relevance x2; citation
    responses = [
        json.dumps({"claims": ["Store at -20C."]}),
        json.dumps(
            {
                "supported": True,
                "reasoning": "Supported",
                "supporting_chunk_ids": ["c1"],
            }
        ),
        json.dumps({"relevant": True, "reasoning": "yes"}),
        json.dumps({"relevant": False, "reasoning": "noise"}),
        json.dumps({"accurate": True, "reasoning": "ok"}),
    ]
    backend = QueueBackend(responses)
    case = EvalCase(
        case_id="t1",
        query="storage?",
        retrieved_chunks=[
            RetrievedChunk("c1", "Store at -20C.", "SOP"),
            RetrievedChunk("c2", "Cafeteria hours.", "Menu"),
        ],
        generated_answer="Store at -20C.",
        cited_chunk_ids=["c1"],
    )
    result = RagEvaluator(backend).evaluate_case(case)
    assert result.error is None
    assert result.hallucination_rate == 0.0
    assert result.retrieval_precision == 0.5
    assert result.citation_accuracy == 1.0


def test_markdown_report_contains_sections() -> None:
    results = [
        CaseResult(
            "bad",
            "What PPE?",
            [
                ClaimVerdict("Need HAZWOPER.", False, "not in docs"),
                ClaimVerdict("Wear gloves.", True, "in SOP"),
            ],
            0.5,
            1.0,
            0.0,
        )
    ]
    summary = RagEvaluator.aggregate(results)
    md = generate_markdown_report(
        results,
        summary,
        client_name="Acme Bio",
        system_name="DocSearch",
    )
    assert "Executive Summary" in md
    assert "Methodology" in md
    assert "Flagged Cases" in md
    assert "Acme Bio" in md
    assert "HAZWOPER" in md
    assert "hallucination" in md.lower()
    report = generate_json_report(results, meta={"client_name": "Acme Bio"})
    assert report["summary"]["n_cases"] == 1
