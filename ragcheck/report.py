"""Client-facing JSON and Markdown audit report generation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from jinja2 import Template

from ragcheck.models import CaseResult

_MARKDOWN_TEMPLATE = Template(
    """# RAG Evaluation Audit Report

**Client:** {{ client_name }}  
**System under audit:** {{ system_name }}  
**Generated:** {{ generated_at }}  
**Framework:** PrismLens (ragcheck) by [prismbase.ai](https://prismbase.ai)  
**Cases evaluated:** {{ summary.n_cases }}

---

## Executive Summary

| Metric | Score | Interpretation |
|--------|------:|----------------|
| **Hallucination rate** | {{ fmt_pct(summary.mean_hallucination_rate) }} | Share of atomic claims in answers **not** supported by retrieved context (lower is better) |
| **Retrieval precision** | {{ fmt_pct(summary.mean_retrieval_precision) }} | Share of retrieved chunks that are relevant to the query (higher is better) |
| **Citation accuracy** | {{ citation_headline }} | Share of claimed citations that actually support the attached claim (higher is better; N/A if none provided) |

{% if summary.n_errors %}
> **Note:** {{ summary.n_errors }} case(s) encountered judge errors and were scored with failover defaults. See per-case notes below.
{% endif %}

### Headline findings

- Mean hallucination rate: **{{ fmt_pct(summary.mean_hallucination_rate) }}** (median {{ fmt_pct(summary.median_hallucination_rate) }})
- Mean retrieval precision: **{{ fmt_pct(summary.mean_retrieval_precision) }}**
- Citation accuracy: **{{ citation_headline }}**{% if summary.n_with_citations %} across {{ summary.n_with_citations }} case(s) with citations{% endif %}

---

## Methodology

PrismLens scores Retrieval-Augmented Generation (RAG) pipelines with an **LLM-as-judge** protocol:

1. **Claim decomposition** — The generated answer is broken into atomic factual claims.
2. **Hallucination rate** — Each claim is checked against the retrieved context only. A claim is unsupported unless the context *clearly and directly* supports it. Outside knowledge is disallowed. Rate = unsupported claims ÷ total claims.
3. **Retrieval precision** — Each retrieved chunk is judged for relevance to the query. Precision = relevant chunks ÷ retrieved chunks.
4. **Citation accuracy** — When the system supplies citation IDs, each claim (or the answer) is checked against those cited chunks only. Accuracy = supporting citations ÷ citation checks.

Judges run at temperature 0 for consistency. Malformed JSON judge outputs trigger one automatic correction retry. Results include short reasoning strings for auditability.

This report is intended for internal quality review and compliance discussions. It does not replace human expert review of regulated content.

---

## Per-Case Breakdown

| Case ID | Hallucination | Retrieval precision | Citation accuracy | Unsupported claims | Notes |
|---------|--------------:|--------------------:|------------------:|-------------------:|-------|
{% for r in results -%}
| `{{ r.case_id }}` | {{ fmt_pct(r.hallucination_rate) }} | {{ fmt_pct(r.retrieval_precision) }} | {{ fmt_cit(r.citation_accuracy) }} | {{ r.unsupported_claims|length }} | {{ note(r) }} |
{% endfor %}

---

## Flagged Cases

Cases with unsupported claims, citation failures, or elevated hallucination risk — recommended for eng / QA review.

{% if flagged_cases %}
{% for block in flagged_cases %}
### Case `{{ block.case_id }}` — hallucination {{ fmt_pct(block.hallucination_rate) }}{% if block.citation_accuracy is not none %}, citation accuracy {{ fmt_pct(block.citation_accuracy) }}{% endif %}

{% if block.error %}
- **Judge error:** {{ block.error }}
{% endif %}
{% if block.unsupported %}
Unsupported claims:

{% for claim in block.unsupported %}
- "{{ claim }}"
{% endfor %}
{% endif %}
{% if block.citation_misses %}
Citation mismatches:

{% for miss in block.citation_misses %}
- Claim: "{{ miss.claim }}" — cited {{ miss.cited_chunk_ids }} (accurate={{ miss.accurate }})
{% endfor %}
{% endif %}
{% if not block.error and not block.unsupported and not block.citation_misses %}
- Flagged for review (see per-case table).
{% endif %}

{% endfor %}
{% else %}
_No cases exceeded flagging thresholds on this run._
{% endif %}

{% if detail_sections %}
---

## Claim-Level Detail (flagged)

{% for block in detail_sections %}
### `{{ block.case_id }}` — {{ block.query }}

| Claim | Supported | Reasoning |
|-------|:---------:|-----------|
{% for c in block.claims -%}
| {{ c.claim | e }} | {{ "yes" if c.supported else "**no**" }} | {{ c.reasoning | e }} |
{% endfor %}

{% endfor %}
{% endif %}

---

*Prepared with PrismLens open-source tooling. Commercial RAG audits and remediation engagement available via [prismbase.ai](https://prismbase.ai).*
""",
    autoescape=False,
)


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _fmt_cit(value: float | None) -> str:
    if value is None:
        return "—"
    return _fmt_pct(value)


def _note(result: CaseResult) -> str:
    if result.error:
        return f"error: {result.error[:80]}"
    flags: list[str] = []
    if result.unsupported_claims:
        flags.append("hallucination")
    if (
        result.citation_accuracy is not None
        and result.citation_accuracy < 1.0
    ):
        flags.append("citation")
    if result.retrieval_precision < 0.5:
        flags.append("noisy retrieval")
    return ", ".join(flags) if flags else "ok"


def generate_json_report(
    results: list[CaseResult],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable report + summary."""
    from ragcheck.evaluator import RagEvaluator

    summary = RagEvaluator.aggregate(results)
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "framework": "prismlens/ragcheck",
            **(meta or {}),
        },
        "summary": summary,
        "results": [r.to_dict() for r in results],
    }


def generate_markdown_report(
    results: list[CaseResult],
    summary: dict[str, Any] | None = None,
    client_name: str = "Client",
    system_name: str = "RAG System",
) -> str:
    """Professional client-facing markdown audit deliverable."""
    from ragcheck.evaluator import RagEvaluator

    if summary is None:
        summary = RagEvaluator.aggregate(results)

    flagged_cases: list[dict[str, Any]] = []
    detail_sections: list[dict[str, Any]] = []
    for r in results:
        citation_misses = [
            v
            for v in r.citation_verdicts
            if not v.get("accurate", True)
        ]
        is_flagged = bool(
            r.error
            or r.unsupported_claims
            or citation_misses
            or r.hallucination_rate > 0
        )
        if not is_flagged:
            continue
        flagged_cases.append(
            {
                "case_id": r.case_id,
                "hallucination_rate": r.hallucination_rate,
                "citation_accuracy": r.citation_accuracy,
                "error": r.error,
                "unsupported": [c.claim for c in r.unsupported_claims],
                "citation_misses": citation_misses,
            }
        )
        if r.claims:
            detail_sections.append(
                {
                    "case_id": r.case_id,
                    "query": r.query,
                    "claims": r.claims,
                }
            )

    # Worst hallucination first, then citation failures
    flagged_cases.sort(
        key=lambda b: (
            -(b["hallucination_rate"] or 0.0),
            0 if b["citation_misses"] else 1,
        )
    )

    cit = summary.get("mean_citation_accuracy")
    citation_headline = _fmt_pct(cit) if cit is not None else "N/A"

    return _MARKDOWN_TEMPLATE.render(
        client_name=client_name,
        system_name=system_name,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=summary,
        results=results,
        flagged_cases=flagged_cases,
        detail_sections=detail_sections,
        citation_headline=citation_headline,
        fmt_pct=_fmt_pct,
        fmt_cit=_fmt_cit,
        note=_note,
    )
