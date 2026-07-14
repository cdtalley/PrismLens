"""RagEvaluator: per-case and dataset-level PrismLens scoring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean, median
from typing import Any, Callable

from ragcheck.backends import LLMBackend
from ragcheck import judges
from ragcheck.models import CaseResult, ClaimVerdict, EvalCase, RetrievedChunk


class RagEvaluator:
    """Score RAG pipelines on hallucination, retrieval precision, and citations."""

    def __init__(
        self,
        backend: LLMBackend,
        max_workers: int = 4,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.backend = backend
        self.max_workers = max(1, max_workers)
        self.progress_callback = progress_callback

    def evaluate_case(self, case: EvalCase) -> CaseResult:
        """Score a single EvalCase. Failures are captured on CaseResult.error."""
        try:
            return self._evaluate_case_inner(case)
        except Exception as exc:  # noqa: BLE001 — surface per-case failure
            return CaseResult(
                case_id=case.case_id,
                query=case.query,
                claims=[],
                hallucination_rate=1.0,
                retrieval_precision=0.0,
                citation_accuracy=None,
                error=str(exc),
            )

    def _evaluate_case_inner(self, case: EvalCase) -> CaseResult:
        claim_texts = judges.extract_claims(self.backend, case.generated_answer)
        claim_verdicts: list[ClaimVerdict] = []
        for text in claim_texts:
            claim_verdicts.append(
                judges.judge_claim_support(
                    self.backend, text, case.retrieved_chunks
                )
            )

        if claim_verdicts:
            unsupported = sum(1 for c in claim_verdicts if not c.supported)
            hallucination_rate = unsupported / len(claim_verdicts)
        else:
            # No factual claims → no hallucination signal; treat as 0.0
            hallucination_rate = 0.0

        relevant_ids: list[str] = []
        for chunk in case.retrieved_chunks:
            if judges.judge_chunk_relevance(self.backend, case.query, chunk):
                relevant_ids.append(chunk.chunk_id)
        if case.retrieved_chunks:
            retrieval_precision = len(relevant_ids) / len(case.retrieved_chunks)
        else:
            retrieval_precision = 0.0

        citation_accuracy: float | None = None
        citation_verdicts: list[dict[str, Any]] = []
        if case.cited_chunk_ids:
            by_id = case.chunk_by_id()
            cited: list[RetrievedChunk] = []
            missing: list[str] = []
            for cid in case.cited_chunk_ids:
                if cid in by_id:
                    cited.append(by_id[cid])
                else:
                    missing.append(cid)

            # Pair each claim with the full cited set (system-level citation list)
            checks: list[bool] = []
            for verdict in claim_verdicts:
                if missing and not cited:
                    ok = False
                    reasoning = f"Cited chunk ids not in retrieved set: {missing}"
                elif not cited:
                    ok = False
                    reasoning = "No resolvable cited chunks"
                else:
                    ok = judges.judge_citation_accuracy(
                        self.backend, verdict.claim, cited
                    )
                    reasoning = "judge_citation_accuracy"
                checks.append(ok)
                citation_verdicts.append(
                    {
                        "claim": verdict.claim,
                        "cited_chunk_ids": list(case.cited_chunk_ids),
                        "accurate": ok,
                        "missing_chunk_ids": list(missing),
                        "reasoning": reasoning,
                    }
                )
            if checks:
                citation_accuracy = sum(1 for x in checks if x) / len(checks)
            else:
                # Citations present but no claims — score whether cited chunks
                # are relevant proxies via a synthetic claim from the answer.
                synthetic = case.generated_answer.strip()
                if synthetic and cited:
                    ok = judges.judge_citation_accuracy(
                        self.backend, synthetic, cited
                    )
                    citation_accuracy = 1.0 if ok else 0.0
                    citation_verdicts.append(
                        {
                            "claim": synthetic,
                            "cited_chunk_ids": list(case.cited_chunk_ids),
                            "accurate": ok,
                            "missing_chunk_ids": list(missing),
                            "reasoning": "answer-level citation check",
                        }
                    )
                else:
                    citation_accuracy = 0.0

        return CaseResult(
            case_id=case.case_id,
            query=case.query,
            claims=claim_verdicts,
            hallucination_rate=hallucination_rate,
            retrieval_precision=retrieval_precision,
            citation_accuracy=citation_accuracy,
            relevant_chunk_ids=relevant_ids,
            citation_verdicts=citation_verdicts,
        )

    def evaluate_dataset(self, cases: list[EvalCase]) -> list[CaseResult]:
        """Evaluate all cases; concurrent via ThreadPoolExecutor (I/O bound)."""
        if not cases:
            return []

        total = len(cases)
        results_by_id: dict[str, CaseResult] = {}
        completed = 0

        if self.max_workers == 1 or total == 1:
            for case in cases:
                result = self.evaluate_case(case)
                results_by_id[case.case_id] = result
                completed += 1
                if self.progress_callback:
                    self.progress_callback(completed, total, case.case_id)
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(self.evaluate_case, case): case for case in cases
                }
                for fut in as_completed(futures):
                    case = futures[fut]
                    result = fut.result()
                    results_by_id[case.case_id] = result
                    completed += 1
                    if self.progress_callback:
                        self.progress_callback(completed, total, case.case_id)

        # Preserve input order
        return [results_by_id[c.case_id] for c in cases]

    @staticmethod
    def aggregate(results: list[CaseResult]) -> dict[str, Any]:
        """Dataset-level summary stats for client-facing reports."""
        if not results:
            return {
                "n_cases": 0,
                "mean_hallucination_rate": None,
                "median_hallucination_rate": None,
                "mean_retrieval_precision": None,
                "mean_citation_accuracy": None,
                "n_with_citations": 0,
                "n_errors": 0,
                "worst_cases_by_hallucination": [],
            }

        halls = [r.hallucination_rate for r in results]
        precs = [r.retrieval_precision for r in results]
        citations = [
            r.citation_accuracy
            for r in results
            if r.citation_accuracy is not None
        ]
        worst = sorted(results, key=lambda r: r.hallucination_rate, reverse=True)[
            :3
        ]

        return {
            "n_cases": len(results),
            "mean_hallucination_rate": mean(halls),
            "median_hallucination_rate": median(halls),
            "mean_retrieval_precision": mean(precs),
            "mean_citation_accuracy": mean(citations) if citations else None,
            "n_with_citations": len(citations),
            "n_errors": sum(1 for r in results if r.error),
            "worst_cases_by_hallucination": [
                {
                    "case_id": w.case_id,
                    "hallucination_rate": w.hallucination_rate,
                    "unsupported_claims": [
                        c.claim for c in w.unsupported_claims
                    ],
                    "error": w.error,
                }
                for w in worst
            ],
        }
