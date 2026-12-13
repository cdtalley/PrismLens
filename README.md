# PrismLens

## In plain language

PrismLens (the `ragcheck` package) scores retrieval cases: did the cited chunk support the claim, and did the judge return parseable JSON. The tests here do not call a model. They check the data objects and the JSON parser.

Who it is for: someone adding a retrieval check to a RAG pipeline.

How it works:

1. A case names the question, the retrieved chunks, and the expected support.
2. A backend would ask a model. The parser accepts the JSON that backend must return.
3. Unknown backend names are rejected.

Quickstart:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Limits: a live judge needs a model endpoint. This quickstart does not claim a hallucination rate.


**Lightweight, open-source RAG evaluation** — score hallucination rate, retrieval precision, and citation accuracy with LLM-as-judge. Built for engineers who need a clear signal on RAG quality, and for teams in regulated domains who must defend retrieval fidelity to compliance stakeholders.

Part of the open toolkit from [prismbase.ai](https://prismbase.ai).

---

## What it does

PrismLens (`ragcheck`) takes a JSONL dataset of query → retrieved chunks → generated answer (optional citations) and produces a **client-ready audit report**:

| Metric | Definition | Direction |
|--------|------------|-----------|
| **Hallucination rate** | % of atomic claims in the answer **not** supported by retrieved context | Lower is better |
| **Retrieval precision** | % of retrieved chunks that are actually relevant to the query | Higher is better |
| **Citation accuracy** | % of claimed citations that support the attached claim *(scored only when citations are provided)* | Higher is better |

Judges are conservative by design: unsupported unless the context *clearly and directly* supports the claim. Temperature is fixed at `0`. JSON parsing strips markdown fences and retries once on malformed output.

Runs **fully free** with local [Ollama](https://ollama.com). Optional Anthropic or OpenAI-compatible backends when you set API keys.

---

## Quickstart (3 commands → sample report)

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Validate the bundled fictional pharma cases
ragcheck validate --input examples/sample_cases.jsonl

# 3a. Offline smoke run (no LLM required)
python examples/run_example.py --mock

# 3b. Or live Ollama
ollama pull llama3.1
ragcheck run \
  --input examples/sample_cases.jsonl \
  --backend ollama \
  --model llama3.1 \
  --output examples/sample_report.md \
  --client "Example Bio" \
  --system-name "DocSearch RAG"
```

Open `examples/sample_report.md` for the audit deliverable.

---

## The three metrics

1. **Hallucination rate** — Decompose the answer into atomic factual claims; ask the judge whether *any* retrieved chunk supports each claim. Rate = unsupported ÷ total claims. Catches invented PPE rules, wrong temperatures, fabrication of policy.
2. **Retrieval precision** — Score each chunk for relevance to the query. Exposes noisy retrievers that flood context with cafeteria menus, vendor brochures, or unrelated SOPs.
3. **Citation accuracy** — When the system emits citation IDs, check whether those *cited* chunks actually support the claim. Flags “looks cited, wrong section” failures common in compliance reviews.

---

## Sample report excerpt

```markdown
# RAG Evaluation Audit Report

**Client:** Example Bio (fictional)
**System under audit:** DocSearch RAG (demo)

## Executive Summary

| Metric                 | Score  |
|------------------------|--------|
| Hallucination rate     | 10.0%  |
| Retrieval precision    | 83.3%  |
| Citation accuracy      | 80.0%  |

## Flagged Cases

### Case `sop-hallucination-02` — hallucination 50.0%
Unsupported claims:
- "operators must complete a 40-hour HAZWOPER certification..."
- "XR-7 vials must be rinsed with acetone after each weighment."

### Case `protocol-citation-mismatch-03`
Citation attached to eligibility criteria for a primary-endpoint claim.
```

The markdown report includes methodology in plain language, a per-case table, and claim-level detail for the worst offenders — suitable to forward without manual rewriting.

---

## Architecture

```mermaid
flowchart LR
    IN[("cases.jsonl<br/>query, retrieved chunks,<br/>answer, optional citations")] --> V["ragcheck validate<br/>(models.py schema)"]
    V --> EV["evaluator.py<br/>ThreadPoolExecutor, 4 workers default"]
    EV --> CE["Claim extraction judge<br/>answer to atomic claims"]
    CE --> SJ["Support judge<br/>each claim vs retrieved context"]
    EV --> RJ["Relevance judge<br/>each chunk vs query"]
    EV --> CJ["Citation judge<br/>cited chunk vs claim"]
    SJ & RJ & CJ --> B["backends.py<br/>Ollama / Anthropic / OpenAI-compatible<br/>temperature 0, JSON parse + 1 retry"]
    SJ --> AGG[Aggregate per case and dataset]
    RJ --> AGG
    CJ --> AGG
    AGG --> R["report.py (Jinja2)"]
    R --> MD["Markdown audit report"]
    R --> JS["JSON report"]
```

## Design decisions & tradeoffs

| Decision | Why | Tradeoff |
|---|---|---|
| **Claim-level scoring** (decompose the answer, then judge each claim) | One unsupported sentence in a long answer is exactly what a compliance reviewer needs to see; whole-answer scores hide it. | More judge calls per case, and claim extraction itself can split or merge claims imperfectly. |
| **Conservative judges, temperature 0** | Unsupported unless the context clearly and directly supports the claim. False alarms are cheaper than missed hallucinations in regulated work. | Can flag paraphrases or inferences a human would accept. |
| **Context-only grounding; outside knowledge disallowed** | Measures whether the RAG system grounded its answer, not whether the answer happens to be true. | A correct answer that the retriever failed to support still counts as a hallucination, by design. |
| **Citation accuracy scored only when citations exist** | Avoids penalizing systems that don't emit citations, and avoids a misleading 0%. | Datasets without citations get two metrics, not three. |
| **Local Ollama first, hosted backends optional** | Free to run, and documents never leave the machine. | Small local judges are noisier than frontier models; judge choice should be held constant across runs you compare. |
| **Minimal dependencies** (`requests`, `rich`, `jinja2`) | Easy to drop into a client environment or CI. | No built-in dashboard; the deliverable is the Markdown/JSON report. |

## Benchmarks / evaluation

Reproduced on Dec 5, 2026 from a clean clone (Python 3.12):

| Check | Result | Command |
|---|---|---|
| Unit tests (judges mock `LLMBackend`) | **21 passed** in about 0.2 s | `pytest -q` |
| End-to-end offline run on the 5 bundled fictional pharma cases, scripted judge | Hallucination **10.0%** (median 0.0%), retrieval precision **83.3%**, citation accuracy **80.0%**, 0 errors; identical to the committed [`examples/sample_report.json`](examples/sample_report.json) | `python examples/run_example.py --mock` |

The bundled cases are built to trip each metric once: `sop-hallucination-02` contains 2 invented claims (50% of its claims), `protocol-citation-mismatch-03` cites the wrong section (citation accuracy 0%), and `batch-noise-05` retrieves an irrelevant chunk (precision 50%). The offline run proves the pipeline, aggregation and report are correct. It is not a measure of judge accuracy: the scripted backend returns known verdicts. Judge agreement with human labels depends on the model you choose, and is the next thing to measure with a labeled set (`ragcheck run --backend ollama --model llama3.1` or a hosted backend).

---

## Input format

`cases.jsonl` — one JSON object per line:

```json
{
  "case_id": "q1",
  "query": "What is the recommended storage temperature for compound X?",
  "retrieved_chunks": [
    {"chunk_id": "c1", "text": "...", "source": "SOP-114.pdf p.3"}
  ],
  "generated_answer": "Compound X should be stored at -20C...",
  "cited_chunk_ids": ["c1"]
}
```

`cited_chunk_ids` is optional; citation accuracy is omitted (shown as N/A) when absent.

---

## Backend setup

| Backend | Selection | Credentials | Notes |
|---------|-----------|-------------|-------|
| **Ollama** (default) | `--backend ollama` | none | `OLLAMA_BASE_URL` (default `http://localhost:11434`) |
| **Anthropic** | `--backend anthropic` | `ANTHROPIC_API_KEY` | Optional `ANTHROPIC_BASE_URL` |
| **OpenAI-compatible** | `--backend openai` | `OPENAI_API_KEY` | Optional `OPENAI_BASE_URL` for Azure/proxies |

```bash
# Env override for default backend
export RAGCHECK_BACKEND=ollama

ragcheck run -i cases.jsonl -b ollama -m llama3.1 -o report.md \
  --client "Acme Bio" --system-name "Acme DocSearch RAG"
```

No API keys are hardcoded. Paid backends are never required.

---

## Python API

```python
from ragcheck import RagEvaluator, get_backend, generate_markdown_report
from ragcheck.models import EvalCase

backend = get_backend("ollama", model="llama3.1")
evaluator = RagEvaluator(backend, max_workers=4)
results = evaluator.evaluate_dataset(cases)
summary = RagEvaluator.aggregate(results)
md = generate_markdown_report(
    results, summary, client_name="Acme Bio", system_name="DocSearch"
)
```

---

## Package layout

```
ragcheck/
  models.py      # EvalCase, RetrievedChunk, ClaimVerdict, CaseResult
  backends.py    # Ollama / Anthropic / OpenAI + JSON-safe parsing
  judges.py      # Claim extraction, support, relevance, citation judges
  evaluator.py   # Concurrent dataset evaluation + aggregation
  report.py      # JSON + client-facing Markdown audit reports
  cli.py         # ragcheck run | validate
```

Dependencies are intentionally minimal: `requests`, `rich` (CLI progress), `jinja2` (report templates).

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
python examples/run_example.py --mock
```

Judge tests mock `LLMBackend` — no live model required.

---

## License

MIT — see [LICENSE](LICENSE).

---

Commercial RAG audits and remediation for regulated / biotech teams are available via [prismbase.ai](https://prismbase.ai).
