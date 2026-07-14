"""argparse CLI for PrismLens (ragcheck)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

from ragcheck.backends import get_backend
from ragcheck.evaluator import RagEvaluator
from ragcheck.models import EvalCase
from ragcheck.report import generate_json_report, generate_markdown_report

console = Console(stderr=True)


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON — {exc}") from exc
        try:
            cases.append(EvalCase.from_dict(obj))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return cases


def cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.input)
    try:
        cases = load_cases(path)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Validation failed:[/red] {exc}")
        return 1
    console.print(
        f"[green]OK[/green] - {len(cases)} case(s) in {path} pass schema checks."
    )
    for c in cases:
        n_chunks = len(c.retrieved_chunks)
        n_cites = len(c.cited_chunk_ids)
        console.print(
            f"  - {c.case_id}: {n_chunks} chunk(s), "
            f"{n_cites} citation id(s)"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    path = Path(args.input)
    try:
        cases = load_cases(path)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Failed to load cases:[/red] {exc}")
        return 1

    if not cases:
        console.print("[yellow]No cases found — nothing to evaluate.[/yellow]")
        return 1

    backend_name = (
        args.backend
        or os.environ.get("RAGCHECK_BACKEND")
        or "ollama"
    )
    model = args.model
    try:
        backend = get_backend(backend_name, model=model)
    except (ValueError, EnvironmentError) as exc:
        console.print(f"[red]Backend error:[/red] {exc}")
        return 1

    console.print(
        f"Evaluating [bold]{len(cases)}[/bold] case(s) with "
        f"[cyan]{backend_name}[/cyan] / [cyan]{backend.model}[/cyan] "
        f"(workers={args.workers})"
    )

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("ragcheck", total=len(cases))

        def on_progress(done: int, total: int, case_id: str) -> None:
            progress.update(
                task_id,
                completed=done,
                description=f"case {case_id}",
            )

        evaluator = RagEvaluator(
            backend=backend,
            max_workers=args.workers,
            progress_callback=on_progress,
        )
        results = evaluator.evaluate_dataset(cases)

    summary = RagEvaluator.aggregate(results)
    meta = {
        "client_name": args.client,
        "system_name": args.system_name,
        "backend": backend_name,
        "model": backend.model,
        "input": str(path),
    }
    json_report = generate_json_report(results, meta=meta)
    md = generate_markdown_report(
        results,
        summary=summary,
        client_name=args.client,
        system_name=args.system_name,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(json_report, indent=2), encoding="utf-8")
        md_path = out.with_suffix(".md")
        md_path.write_text(md, encoding="utf-8")
        console.print(f"[green]Wrote[/green] {out} and {md_path}")
    else:
        out.write_text(md, encoding="utf-8")
        json_path = out.with_suffix(".json")
        if json_path == out:
            json_path = out.with_name(out.stem + ".report.json")
        json_path.write_text(
            json.dumps(json_report, indent=2), encoding="utf-8"
        )
        console.print(f"[green]Wrote[/green] {out} and {json_path}")

    cit = summary["mean_citation_accuracy"]
    cit_s = "N/A" if cit is None else f"{cit * 100:.1f}%"
    console.print(
        f"Hallucination {summary['mean_hallucination_rate'] * 100:.1f}% | "
        f"Retrieval precision {summary['mean_retrieval_precision'] * 100:.1f}% | "
        f"Citation accuracy {cit_s}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragcheck",
        description=(
            "PrismLens (ragcheck): RAG evaluation for hallucination rate, "
            "retrieval precision, and citation accuracy."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Schema-check a cases.jsonl file")
    p_val.add_argument("--input", "-i", required=True, help="Path to cases.jsonl")
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Evaluate cases and write an audit report")
    p_run.add_argument("--input", "-i", required=True, help="Path to cases.jsonl")
    p_run.add_argument(
        "--backend",
        "-b",
        choices=["ollama", "anthropic", "openai"],
        default=None,
        help="Judge backend (default: env RAGCHECK_BACKEND or ollama)",
    )
    p_run.add_argument(
        "--model",
        "-m",
        default=None,
        help="Model name for the selected backend",
    )
    p_run.add_argument(
        "--output",
        "-o",
        default="report.md",
        help="Output path (.md or .json); companion file written automatically",
    )
    p_run.add_argument(
        "--client",
        default="Client",
        help="Client name for the audit report header",
    )
    p_run.add_argument(
        "--system-name",
        default="RAG System",
        help="Name of the system under audit",
    )
    p_run.add_argument(
        "--workers",
        type=int,
        default=4,
        help="ThreadPool worker count for concurrent judge calls",
    )
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    sys.exit(code)


if __name__ == "__main__":
    main()
