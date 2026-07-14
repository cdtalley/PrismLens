"""Core data models for PrismLens RAG evaluation cases and results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    """A single retrieved context chunk presented to the generator."""

    chunk_id: str
    text: str
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievedChunk:
        if "chunk_id" not in data or "text" not in data:
            raise ValueError("RetrievedChunk requires 'chunk_id' and 'text'")
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"]),
            source=str(data.get("source", "") or ""),
        )


@dataclass
class EvalCase:
    """One query / retrieval / generation evaluation unit."""

    case_id: str
    query: str
    retrieved_chunks: list[RetrievedChunk]
    generated_answer: str
    cited_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "generated_answer": self.generated_answer,
            "cited_chunk_ids": list(self.cited_chunk_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        required = ("case_id", "query", "retrieved_chunks", "generated_answer")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"EvalCase missing required fields: {missing}")
        if not isinstance(data["retrieved_chunks"], list):
            raise ValueError("retrieved_chunks must be a list")
        chunks = [RetrievedChunk.from_dict(c) for c in data["retrieved_chunks"]]
        cited = data.get("cited_chunk_ids") or []
        if not isinstance(cited, list):
            raise ValueError("cited_chunk_ids must be a list")
        return cls(
            case_id=str(data["case_id"]),
            query=str(data["query"]),
            retrieved_chunks=chunks,
            generated_answer=str(data["generated_answer"]),
            cited_chunk_ids=[str(x) for x in cited],
        )

    def chunk_by_id(self) -> dict[str, RetrievedChunk]:
        return {c.chunk_id: c for c in self.retrieved_chunks}


@dataclass
class ClaimVerdict:
    """Judge outcome for a single atomic claim against retrieved context."""

    claim: str
    supported: bool
    reasoning: str
    supporting_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaimVerdict:
        if "claim" not in data or "supported" not in data:
            raise ValueError("ClaimVerdict requires 'claim' and 'supported'")
        return cls(
            claim=str(data["claim"]),
            supported=bool(data["supported"]),
            reasoning=str(data.get("reasoning", "") or ""),
            supporting_chunk_ids=[
                str(x) for x in (data.get("supporting_chunk_ids") or [])
            ],
        )


@dataclass
class CaseResult:
    """Per-case metric bundle and audit detail."""

    case_id: str
    query: str
    claims: list[ClaimVerdict]
    hallucination_rate: float
    retrieval_precision: float
    citation_accuracy: float | None
    relevant_chunk_ids: list[str] = field(default_factory=list)
    citation_verdicts: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "claims": [c.to_dict() for c in self.claims],
            "hallucination_rate": self.hallucination_rate,
            "retrieval_precision": self.retrieval_precision,
            "citation_accuracy": self.citation_accuracy,
            "relevant_chunk_ids": list(self.relevant_chunk_ids),
            "citation_verdicts": list(self.citation_verdicts),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseResult:
        claims = [ClaimVerdict.from_dict(c) for c in data.get("claims", [])]
        return cls(
            case_id=str(data["case_id"]),
            query=str(data.get("query", "")),
            claims=claims,
            hallucination_rate=float(data.get("hallucination_rate", 0.0)),
            retrieval_precision=float(data.get("retrieval_precision", 0.0)),
            citation_accuracy=(
                None
                if data.get("citation_accuracy") is None
                else float(data["citation_accuracy"])
            ),
            relevant_chunk_ids=[
                str(x) for x in (data.get("relevant_chunk_ids") or [])
            ],
            citation_verdicts=list(data.get("citation_verdicts") or []),
            error=data.get("error"),
        )

    @property
    def unsupported_claims(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if not c.supported]
