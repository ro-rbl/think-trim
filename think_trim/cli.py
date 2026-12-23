"""Command-line interface for think-trim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from think_trim import __version__
from think_trim.analyzer import DEFAULT_SAFETY_BUFFER, analyze_records
from think_trim.capture import DEFAULT_TIMEOUT_SECONDS, capture_prompts, load_prompts_file, resolve_ollama_host
from think_trim.loaders import load_paths
from think_trim.report import format_terminal, render_html, render_json, render_svg

DEMO_SAMPLE_PATH = Path(__file__).resolve().parent.parent / "examples" / "sample_traces.jsonl"


def _add_report_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--buffer",
        type=int,
        default=DEFAULT_SAFETY_BUFFER,
        help=f"Safety buffer tokens added to num_predict recommendations (default: {DEFAULT_SAFETY_BUFFER}).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum worst-offender traces to display in the terminal table (default: 10).",
    )
    parser.add_argument("--svg", type=Path, help="Write dark-mode SVG breakdown chart to this path.")
    parser.add_argument("--html", type=Path, help="Write standalone dark-mode HTML timeline report to this path.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report to stdout.")
    parser.add_argument("--out-json", type=Path, help="Write JSON report to this path (still prints terminal output).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="think-trim",
        description="Quantify wasted thinking tokens in local LLM reasoning traces and recommend num_predict cutoffs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_p = subparsers.add_parser("analyze", help="Analyze one or more trace files or directories.")
    analyze_p.add_argument("paths", nargs="+", help="Files or directories (.jsonl, .json, .md, .txt, .log).")
    analyze_p.add_argument(
        "--raw",
        action="store_true",
        help="Treat plain-text inputs (or JSON text without <think> tags) as raw thinking traces.",
    )
    _add_report_flags(analyze_p)

    demo_p = subparsers.add_parser("demo", help="Run analysis on bundled example traces.")
    _add_report_flags(demo_p)

    capture_p = subparsers.add_parser("capture", help="Capture reasoning traces from an Ollama /api/chat server.")
    capture_p.add_argument("--model", required=True, help="Ollama model name (e.g. qwen3:8b).")
    capture_p.add_argument("--prompts", required=True, type=Path, help="Prompts file (.txt, .json, or .jsonl).")
    capture_p.add_argument("--out", required=True, type=Path, help="Output JSONL path (appended incrementally + fsync).")
    capture_p.add_argument(
        "--host",
        default=None,
        help="Ollama host URL (default: $OLLAMA_HOST or http://127.0.0.1:11434).",
    )
    capture_p.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    capture_p.add_argument("--num-predict", type=int, default=None, help="Optional options.num_predict limit.")
    capture_p.add_argument("--temperature", type=float, default=None, help="Optional options.temperature.")
    capture_p.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    capture_p.add_argument("--no-think", action="store_true", help="Do not send think: true in the request payload.")

    return parser


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_analysis(paths: Sequence[str | Path], args: argparse.Namespace, raw: bool = False) -> int:
    warnings: list[str] = []
    try:
        records = load_paths(paths, raw=raw, warnings=warnings)
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for warn in warnings:
        print(f"warning: {warn}", file=sys.stderr)

    if not records:
        print("error: no traces found in the provided input(s).", file=sys.stderr)
        return 1

    report = analyze_records(records, safety_buffer=args.buffer)

    if args.svg is not None:
        _write_text(args.svg, render_svg(report))
        print(f"wrote SVG chart: {args.svg}", file=sys.stderr)

    if args.html is not None:
        _write_text(args.html, render_html(report))
        print(f"wrote HTML report: {args.html}", file=sys.stderr)

    if args.out_json is not None:
        _write_text(args.out_json, render_json(report))
        print(f"wrote JSON report: {args.out_json}", file=sys.stderr)

    if args.as_json:
        print(render_json(report))
    else:
        print(format_terminal(report, top_n=args.top))

    return 0


def _run_capture(args: argparse.Namespace) -> int:
    try:
        prompts = load_prompts_file(args.prompts)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not prompts:
        print(f"error: no prompts found in {args.prompts}", file=sys.stderr)
        return 1

    resolved_host = resolve_ollama_host(args.host)
    print(f"capturing {len(prompts)} prompt(s) from {resolved_host} using model '{args.model}' -> {args.out}", file=sys.stderr)

    try:
        results = capture_prompts(
            model=args.model,
            prompts=prompts,
            out_path=args.out,
            host=args.host,
            timeout=args.timeout,
            think=not args.no_think,
            num_predict=args.num_predict,
            temperature=args.temperature,
            system=args.system,
        )
    except Exception as exc:
        print(f"error: capture failed: {exc}", file=sys.stderr)
        return 1

    print(f"captured {len(results)} trace(s) into {args.out}", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        return _run_analysis(args.paths, args, raw=args.raw)
    if args.command == "demo":
        if not DEMO_SAMPLE_PATH.exists():
            print(f"error: bundled sample file missing: {DEMO_SAMPLE_PATH}", file=sys.stderr)
            return 1
        return _run_analysis([DEMO_SAMPLE_PATH], args, raw=False)
    if args.command == "capture":
        return _run_capture(args)

    parser.print_help()
    return 2
