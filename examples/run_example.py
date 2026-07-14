#!/usr/bin/env python3
"""End-to-end PrismLens example against Ollama (or a mock backend).

Usage:
  # Live Ollama (default — requires ollama serve + pulled model)
  python examples/run_example.py

  # Mock judge (no network; for CI / smoke tests)
  python examples/run_example.py --mock

  # Explicit live backend
  python examples/run_example.py --backend ollama --model llama3.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ragcheck.backends import LLMBackend, get_backend, parse_json_response
from ragcheck.cli import load_cases
from ragcheck.evaluator import RagEvaluator
from ragcheck.report import generate_json_report, generate_markdown_report


class ScriptedJudgeBackend(LLMBackend):
    """Deterministic mock judge for offline demos and CI.

    Returns conservative, case-aware JSON based on prompt keywords so the
    sample dataset produces a realistic audit (hallucination + citation miss).
    """

    def __init__(self) -> None:
        super().__init__(model="mock-judge", temperature=0.0)

    def _complete_once(self, prompt: str) -> str:
        p = prompt.lower()

        # Citation accuracy judgments
        if '"accurate"' in p or "cited chunks" in p:
            # Protocol case cites eligibility chunk c8 for primary endpoint
            if "hba1c" in p and ("18–75" in prompt or "18-75" in prompt or "metformin" in p):
                return json.dumps(
                    {
                        "accurate": False,
                        "reasoning": (
                            "Cited chunk describes subject eligibility, not the "
                            "primary endpoint definition."
                        ),
                    }
                )
            return json.dumps(
                {
                    "accurate": True,
                    "reasoning": "Cited chunks directly support the claim.",
                }
            )

        # Chunk relevance
        if '"relevant"' in p or "mark relevant=" in p:
            noise_markers = (
                "cafeteria",
                "cleaning validation",
                "vendor brochure",
                "swab recovery",
                "column packing",
            )
            relevant = not any(m in p for m in noise_markers)
            return json.dumps(
                {
                    "relevant": relevant,
                    "reasoning": (
                        "Chunk addresses the query."
                        if relevant
                        else "Chunk is off-topic noise."
                    ),
                }
            )

        # Claim support
        if '"supported"' in p or "supporting_chunk_ids" in p:
            hallucinated = (
                "hazwoper" in p
                or "acetone" in p
                or "40-hour" in p
            )
            if hallucinated:
                return json.dumps(
                    {
                        "supported": False,
                        "reasoning": (
                            "Claim is not stated in any retrieved chunk."
                        ),
                        "supporting_chunk_ids": [],
                    }
                )
            # Infer a chunk id if present in prompt
            chunk_ids = []
            for token in ("c1", "c2", "c4", "c5", "c6", "c9", "c10", "c11"):
                if f"[{token}]" in prompt:
                    chunk_ids.append(token)
                    break
            return json.dumps(
                {
                    "supported": True,
                    "reasoning": "Claim is directly supported by retrieved context.",
                    "supporting_chunk_ids": chunk_ids,
                }
            )

        # Claim extraction
        if '"claims"' in p or "atomic factual claim" in p:
            answer = _extract_quoted_block(prompt, "Generated answer:")
            claims = _rough_split_claims(answer)
            return json.dumps({"claims": claims})

        return json.dumps({"error": "unhandled mock prompt"})


def _extract_quoted_block(prompt: str, marker: str) -> str:
    idx = prompt.find(marker)
    if idx < 0:
        return prompt
    rest = prompt[idx + len(marker) :]
    if '"""' in rest:
        parts = rest.split('"""')
        if len(parts) >= 2:
            return parts[1].strip()
    return rest.strip()


def _rough_split_claims(answer: str) -> list[str]:
    """Simple sentence split sufficient for the fictional sample answers."""
    parts: list[str] = []
    for sentence in answer.replace("\n", " ").split("."):
        s = sentence.strip()
        if not s:
            continue
        # Split obvious compound fabrications in the demo dataset
        if "hazwoper" in s.lower() and " and " in s.lower():
            for piece in s.split(", and "):
                piece = piece.strip()
                if piece.lower().startswith("in addition,"):
                    piece = piece[len("In addition,") :].strip()
                if piece:
                    parts.append(piece[0].upper() + piece[1:] + ".")
            continue
        parts.append(s + ".")
    return parts or ([answer.strip()] if answer.strip() else [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(Path(__file__).with_name("sample_cases.jsonl")),
        help="Path to cases.jsonl",
    )
    parser.add_argument("--backend", default="ollama")
    parser.add_argument("--model", default="llama3.1")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use ScriptedJudgeBackend (no live LLM)",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "examples" / "sample_report.md"),
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cases = load_cases(Path(args.input))
    if args.mock:
        backend: LLMBackend = ScriptedJudgeBackend()
        print("Using ScriptedJudgeBackend (offline mock)")
    else:
        backend = get_backend(args.backend, model=args.model)
        print(f"Using {args.backend} / {backend.model}")

    evaluator = RagEvaluator(backend=backend, max_workers=args.workers)
    results = evaluator.evaluate_dataset(cases)
    summary = RagEvaluator.aggregate(results)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = generate_markdown_report(
        results,
        summary=summary,
        client_name="Example Bio (fictional)",
        system_name="DocSearch RAG (demo)",
    )
    out.write_text(md, encoding="utf-8")
    json_path = out.with_suffix(".json")
    json_path.write_text(
        json.dumps(generate_json_report(results, meta={"demo": True}), indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {out}")
    print(f"Wrote {json_path}")
    print(
        f"mean hallucination={summary['mean_hallucination_rate']:.3f} "
        f"mean retrieval_precision={summary['mean_retrieval_precision']:.3f} "
        f"mean citation_accuracy={summary['mean_citation_accuracy']}"
    )
    # Touch parse helper so import path stays warm for tests
    _ = parse_json_response
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
