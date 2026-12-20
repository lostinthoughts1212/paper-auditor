"""Auditable Markdown report generator with grouped findings and telemetry footer."""

from __future__ import annotations

from auditor.checks import AuditFinding, AuditResult, FindingSeverity
from auditor.ingest import ParsedPaper
from auditor.llm_client import AuditTelemetry


def _render_finding(finding: AuditFinding) -> str:
    lines = [
        f"- [ ] **[{finding.rule_id}] {finding.title}**",
        f"  - **Location:** `{finding.location}`",
        f"  - **Details:** {finding.details}",
    ]
    if finding.math_receipt:
        lines.append(f"  - **Python Math Receipt:** `{finding.math_receipt}`")
    return "\n".join(lines)


def generate_markdown_report(
    paper: ParsedPaper,
    audit_result: AuditResult,
    telemetry: AuditTelemetry,
) -> str:
    """Render a clean, auditable Markdown checklist report with telemetry footer."""
    critical = [
        f for f in audit_result.findings if f.severity == FindingSeverity.CRITICAL_DISCREPANCY
    ]
    scope_and_citation = [
        f for f in audit_result.findings if f.severity == FindingSeverity.SCOPE_AND_CITATION
    ]

    sections: list[str] = [
        f"# Research Paper Data Audit Report: `{paper.arxiv_id}`",
        "",
        f"- **Critical Discrepancies:** {len(critical)}",
        f"- **Scope & Citation Flags:** {len(scope_and_citation)}",
        f"- **Tables Parsed:** {audit_result.tables_parsed}",
        f"- **Quantitative Claims Extracted:** {audit_result.claims_extracted}",
        "",
        "## [CRITICAL_DISCREPANCY]",
        "",
    ]

    if critical:
        sections.extend(_render_finding(f) for f in critical)
    else:
        sections.append("- [x] No confirmed arithmetic, transcription, or statistical discrepancies detected.")

    sections.extend(["", "## [SCOPE_AND_CITATION]", ""])

    if scope_and_citation:
        sections.extend(_render_finding(f) for f in scope_and_citation)
    else:
        sections.append("- [x] No uncited tables, empty numeric cells, placeholders, or abstract/body drift detected.")

    sections.extend(
        [
            "",
            "## Audit Telemetry",
            "",
            f"- **Model Used:** `{telemetry.model_used}`"
            + (f" (fallback triggered from `{telemetry.primary_model}`)" if telemetry.fallback_triggered else ""),
            f"- **API Calls:** {telemetry.api_calls_made}/{telemetry.api_calls_planned}",
            f"- **Tokens Used:** {telemetry.tokens_used} (prompt={telemetry.prompt_tokens}, output={telemetry.output_tokens})",
            f"- **Retries Performed:** {telemetry.retries_performed}",
            f"- **Tables Parsed:** {audit_result.tables_parsed}",
            f"- **Claims Extracted:** {audit_result.claims_extracted}",
            "",
            "### Skipped Rules (Explicit Non-Silent Audit Trail)",
            "",
        ]
    )

    if audit_result.skipped_rules:
        for sr in audit_result.skipped_rules:
            sections.append(f"- `{sr.rule_id}` on **{sr.target}**: {sr.reason}")
    else:
        sections.append("- None")

    return "\n".join(sections) + "\n"
