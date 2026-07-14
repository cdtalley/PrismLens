# PrismLens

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
| Hallucination rate     | 12.5%  |
| Retrieval precision    | 71.4%  |
| Citation accuracy      | 80.0%  |

## Flagged Cases

### Case `sop-hallucination-02` — hallucination 40.0%
Unsupported claims:
- "operators must complete a 40-hour HAZWOPER certification..."
- "XR-7 vials must be rinsed with acetone after each weighment."

### Case `protocol-citation-mismatch-03`
Citation attached to eligibility criteria for a primary-endpoint claim.
```

The markdown report includes methodology in plain language, a per-case table, and claim-level detail for the worst offenders — suitable to forward without manual rewriting.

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
