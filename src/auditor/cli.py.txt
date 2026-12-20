"""CLI entrypoint for paper-auditor: `audit <arxiv_id> --out report.md`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from auditor.checks import run_all_checks
from auditor.ingest import ingest_paper
from auditor.llm_client import GeminiAuditClient
from auditor.report import generate_markdown_report


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        load_dotenv()
    except ImportError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audit",
        description="Hybrid Deterministic + LLM Research Paper Data Auditor for arXiv LaTeX sources.",
    )
    parser.add_argument(
        "arxiv_id",
        help="arXiv identifier (e.g., 2611.15917v1, 2611.20762v1, 2307.14585v1) or label when using --tex-file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for the generated Markdown audit report (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.getenv("AUDITOR_CACHE_DIR", ".cache/arxiv")),
        help="Local cache directory for downloaded arXiv source bundles (default: .cache/arxiv).",
    )
    parser.add_argument(
        "--tex-file",
        type=Path,
        default=None,
        help="Optional local root .tex file to audit instead of downloading from arXiv.",
    )
    parser.add_argument(
        "--primary-model",
        type=str,
        default=None,
        help="Primary Gemini model (default: gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=None,
        help="Fallback Gemini model on 429/quota errors (default: gemini-3.8-flash).",
    )
    return parser


def run_audit(
    arxiv_id: str,
    out_path: Optional[Path] = None,
    cache_dir: Path = Path(".cache/arxiv"),
    local_tex_path: Optional[Path] = None,
    primary_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
) -> str:
    """Execute the full ingest -> 2-call LLM tag -> deterministic checks -> Markdown pipeline."""
    paper = ingest_paper(
        arxiv_id=arxiv_id,
        cache_dir=cache_dir,
        local_tex_path=local_tex_path,
    )
    llm_client = GeminiAuditClient(
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    table_batch = llm_client.classify_tables(paper)
    claim_batch = llm_client.extract_prose_claims(paper)

    audit_result = run_all_checks(
        paper=paper,
        table_batch=table_batch,
        claim_batch=claim_batch,
    )
    markdown = generate_markdown_report(
        paper=paper,
        audit_result=audit_result,
        telemetry=llm_client.telemetry,
    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")

    return markdown


def main(argv: Optional[list[str]] = None) -> int:
    _load_dotenv_if_available()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = run_audit(
            arxiv_id=args.arxiv_id,
            out_path=args.out,
            cache_dir=args.cache_dir,
            local_tex_path=args.tex_file,
            primary_model=args.primary_model,
            fallback_model=args.fallback_model,
        )
    except Exception as exc:
        print(f"[paper-auditor] Error: {exc}", file=sys.stderr)
        return 1

    if args.out is None:
        print(report)
    else:
        print(f"Audit report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
