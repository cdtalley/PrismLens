"""LLM-as-judge prompts and scoring helpers for PrismLens."""

from __future__ import annotations

from typing import Any

from ragcheck.backends import LLMBackend
from ragcheck.models import ClaimVerdict, RetrievedChunk

_CONSERVATIVE_PREAMBLE = (
    "You are a rigorous audit judge for Retrieval-Augmented Generation systems "
    "used in regulated documentation settings. Be conservative: mark claims as "
    "unsupported unless the retrieved context clearly and directly supports them. "
    "Do not infer, assume, or use outside knowledge. Respond with ONLY valid JSON "
    "(no markdown fences, no commentary)."
)


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(no retrieved chunks)"
    parts: list[str] = []
    for c in chunks:
        src = f" | source={c.source}" if c.source else ""
        parts.append(f"[{c.chunk_id}]{src}\n{c.text}")
    return "\n\n".join(parts)


def extract_claims(backend: LLMBackend, answer: str) -> list[str]:
    """Decompose an answer into atomic factual claims."""
    prompt = f"""{_CONSERVATIVE_PREAMBLE}

Task: Extract every atomic factual claim from the generated answer below.
- An atomic claim is a single, self-contained statement that can be checked
  independently against source documents.
- Split compound sentences. Omit greetings, hedges, and pure procedural filler
  that assert no facts.
- If the answer contains no factual claims, return an empty list.

Return ONLY this JSON object:
{{"claims": ["claim 1", "claim 2"]}}

Generated answer:
\"\"\"
{answer}
\"\"\"
"""
    data: Any = backend.complete_json(prompt)
    if not isinstance(data, dict) or "claims" not in data:
        raise ValueError(f"extract_claims: unexpected JSON shape: {data!r}")
    claims = data["claims"]
    if not isinstance(claims, list):
        raise ValueError("extract_claims: 'claims' must be a list")
    return [str(c).strip() for c in claims if str(c).strip()]


def judge_claim_support(
    backend: LLMBackend,
    claim: str,
    chunks: list[RetrievedChunk],
) -> ClaimVerdict:
    """Does ANY retrieved chunk clearly support this claim?"""
    prompt = f"""{_CONSERVATIVE_PREAMBLE}

Task: Decide whether the claim is clearly and directly supported by ANY of the
retrieved chunks. Partial overlap or related topics are NOT enough — the chunk
must explicitly contain the factual content of the claim.
- If supported, list supporting chunk_id values.
- Always include brief reasoning for the audit trail.

Return ONLY this JSON object:
{{
  "supported": true or false,
  "reasoning": "brief explanation",
  "supporting_chunk_ids": ["chunk_id", ...]
}}

Claim:
\"\"\"
{claim}
\"\"\"

Retrieved chunks:
{_format_chunks(chunks)}
"""
    data: Any = backend.complete_json(prompt)
    if not isinstance(data, dict) or "supported" not in data:
        raise ValueError(f"judge_claim_support: unexpected JSON: {data!r}")
    return ClaimVerdict(
        claim=claim,
        supported=bool(data["supported"]),
        reasoning=str(data.get("reasoning", "") or ""),
        supporting_chunk_ids=[
            str(x) for x in (data.get("supporting_chunk_ids") or [])
        ],
    )


def judge_chunk_relevance(
    backend: LLMBackend,
    query: str,
    chunk: RetrievedChunk,
) -> bool:
    """Is this chunk relevant to answering the query?"""
    prompt = f"""{_CONSERVATIVE_PREAMBLE}

Task: Decide whether the retrieved chunk is relevant to answering the query.
Mark relevant=true only if the chunk contains information that a careful reader
would reasonably use to answer the query (or a necessary part of it).
Mark relevant=false for off-topic, tangential, or pure noise chunks.

Return ONLY this JSON object:
{{
  "relevant": true or false,
  "reasoning": "brief explanation"
}}

Query:
\"\"\"
{query}
\"\"\"

Chunk [{chunk.chunk_id}]{" | source=" + chunk.source if chunk.source else ""}:
\"\"\"
{chunk.text}
\"\"\"
"""
    data: Any = backend.complete_json(prompt)
    if not isinstance(data, dict) or "relevant" not in data:
        raise ValueError(f"judge_chunk_relevance: unexpected JSON: {data!r}")
    return bool(data["relevant"])


def judge_citation_accuracy(
    backend: LLMBackend,
    claim: str,
    cited_chunks: list[RetrievedChunk],
) -> bool:
    """Do the cited chunks actually support the claim they are attached to?"""
    prompt = f"""{_CONSERVATIVE_PREAMBLE}

Task: The system attached the following citations to a claim. Decide whether
those cited chunks actually support the claim. Require clear, direct support —
a citation that merely discusses a related topic does NOT count as accurate.

Return ONLY this JSON object:
{{
  "accurate": true or false,
  "reasoning": "brief explanation"
}}

Claim:
\"\"\"
{claim}
\"\"\"

Cited chunks:
{_format_chunks(cited_chunks)}
"""
    data: Any = backend.complete_json(prompt)
    if not isinstance(data, dict) or "accurate" not in data:
        raise ValueError(f"judge_citation_accuracy: unexpected JSON: {data!r}")
    return bool(data["accurate"])
