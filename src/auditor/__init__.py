"""Hybrid Deterministic + LLM Research Paper Data Auditor."""

__version__ = "0.1.0"

from auditor.checks import AuditFinding, AuditResult, FindingSeverity, SkippedRule, run_all_checks
from auditor.ingest import ParsedCell, ParsedPaper, ParsedTable, ingest_latex_source, ingest_paper
from auditor.llm_client import AuditTelemetry, GeminiAuditClient
from auditor.report import generate_markdown_report
from auditor.schemas import (
    ColumnSemanticType,
    ColumnTag,
    ProseClaimBatch,
    QuantitativeClaim,
    ScopeAlignmentCheck,
    TableClassificationBatch,
    TableMetadata,
)

__all__ = [
    "__version__",
    "AuditFinding",
    "AuditResult",
    "AuditTelemetry",
    "ColumnSemanticType",
    "ColumnTag",
    "FindingSeverity",
    "GeminiAuditClient",
    "ParsedCell",
    "ParsedPaper",
    "ParsedTable",
    "ProseClaimBatch",
    "QuantitativeClaim",
    "ScopeAlignmentCheck",
    "SkippedRule",
    "TableClassificationBatch",
    "TableMetadata",
    "generate_markdown_report",
    "ingest_latex_source",
    "ingest_paper",
    "run_all_checks",
]
