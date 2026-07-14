"""PrismLens / ragcheck — lightweight RAG evaluation via LLM-as-judge."""

from ragcheck.backends import (
    AnthropicBackend,
    LLMBackend,
    OllamaBackend,
    OpenAIBackend,
    get_backend,
)
from ragcheck.evaluator import RagEvaluator
from ragcheck.models import (
    CaseResult,
    ClaimVerdict,
    EvalCase,
    RetrievedChunk,
)
from ragcheck.report import generate_json_report, generate_markdown_report

__version__ = "0.1.0"

__all__ = [
    "AnthropicBackend",
    "CaseResult",
    "ClaimVerdict",
    "EvalCase",
    "LLMBackend",
    "OllamaBackend",
    "OpenAIBackend",
    "RagEvaluator",
    "RetrievedChunk",
    "generate_json_report",
    "generate_markdown_report",
    "get_backend",
    "__version__",
]
