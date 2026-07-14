# RAG Evaluation Audit Report

**Client:** Example Bio (fictional)  
**System under audit:** DocSearch RAG (demo)  
**Generated:** 2026-07-14 22:50 UTC  
**Framework:** PrismLens (ragcheck) by [prismbase.ai](https://prismbase.ai)  
**Cases evaluated:** 5

---

## Executive Summary

| Metric | Score | Interpretation |
|--------|------:|----------------|
| **Hallucination rate** | 10.0% | Share of atomic claims in answers **not** supported by retrieved context (lower is better) |
| **Retrieval precision** | 83.3% | Share of retrieved chunks that are relevant to the query (higher is better) |
| **Citation accuracy** | 80.0% | Share of claimed citations that actually support the attached claim (higher is better; N/A if none provided) |



### Headline findings

- Mean hallucination rate: **10.0%** (median 0.0%)
- Mean retrieval precision: **83.3%**
- Citation accuracy: **80.0%** across 5 case(s) with citations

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
| `sop-storage-01` | 0.0% | 66.7% | 100.0% | 0 | ok |
| `sop-hallucination-02` | 50.0% | 100.0% | 100.0% | 2 | hallucination |
| `protocol-citation-mismatch-03` | 0.0% | 100.0% | 0.0% | 0 | citation |
| `sop-stability-04` | 0.0% | 100.0% | 100.0% | 0 | ok |
| `batch-noise-05` | 0.0% | 50.0% | 100.0% | 0 | ok |


---

## Flagged Cases

Cases with unsupported claims, citation failures, or elevated hallucination risk — recommended for eng / QA review.



### Case `sop-hallucination-02` — hallucination 50.0%, citation accuracy 100.0%



Unsupported claims:


- "Operators must complete a 40-hour HAZWOPER certification before entering the dispensary."

- "XR-7 vials must be rinsed with acetone after each weighment."






### Case `protocol-citation-mismatch-03` — hallucination 0.0%, citation accuracy 0.0%




Citation mismatches:


- Claim: "The primary endpoint of Study CT-441 is the change from baseline in HbA1c (%) at Week 24 in the intent-to-treat population." — cited ['c8'] (accurate=False)








---

## Claim-Level Detail (flagged)


### `sop-hallucination-02` — What personal protective equipment is required when weighing Compound XR-7 in the dispensary?

| Claim | Supported | Reasoning |
|-------|:---------:|-----------|
| When weighing Compound XR-7, operators must wear nitrile gloves, a disposable lab coat, and safety glasses. | yes | Claim is directly supported by retrieved context. |
| A fitted respirator is required only if visible dust is generated. | yes | Claim is directly supported by retrieved context. |
| Operators must complete a 40-hour HAZWOPER certification before entering the dispensary. | **no** | Claim is not stated in any retrieved chunk. |
| XR-7 vials must be rinsed with acetone after each weighment. | **no** | Claim is not stated in any retrieved chunk. |



### `protocol-citation-mismatch-03` — What is the primary endpoint of Study CT-441?

| Claim | Supported | Reasoning |
|-------|:---------:|-----------|
| The primary endpoint of Study CT-441 is the change from baseline in HbA1c (%) at Week 24 in the intent-to-treat population. | yes | Claim is directly supported by retrieved context. |





---

*Prepared with PrismLens open-source tooling. Commercial RAG audits and remediation engagement available via [prismbase.ai](https://prismbase.ai).*