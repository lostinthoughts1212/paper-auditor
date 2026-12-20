"""Strict Pydantic v2 schemas for Gemini Structured Outputs.

These schemas enforce strict separation of concerns: the LLM produces only
semantic column classifications and structured prose extractions, while all
arithmetic and statistical verification runs deterministically in Python.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ColumnSemanticType(str, Enum):
    """Semantic math rule governing a parsed table column."""

    partition_pct = "partition_pct"
    quadrature_error = "quadrature_error"
    linear_sum = "linear_sum"
    independent_metric = "independent_metric"
    stat_test = "stat_test"
    identifier_or_text = "identifier_or_text"


class ColumnTag(BaseModel):
    """Semantic classification for a single table column."""

    model_config = ConfigDict(extra="forbid")

    col_index: int = Field(..., ge=0, description="Zero-based column index in the parsed table.")
    header_name: str = Field(..., description="Cleaned column header name.")
    semantic_type: ColumnSemanticType = Field(
        ...,
        description="Semantic rule type determining which deterministic math check applies.",
    )
    unit_or_scale: Optional[str] = Field(
        default=None,
        description="Optional unit or scale factor (e.g., '%', 'ms', '10^-9', 'events').",
    )
    reasoning: str = Field(
        ...,
        description="Brief justification for the assigned semantic_type.",
    )


class TableMetadata(BaseModel):
    """Semantic metadata for a single table returned by API Call 1."""

    model_config = ConfigDict(extra="forbid")

    table_id: str = Field(..., description="Canonical table identifier, e.g. 'Table 1'.")
    has_total_row: bool = Field(
        ...,
        description="Whether the table includes a summary/total row combining rows above it.",
    )
    total_row_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Zero-based index into data rows for the total row, if has_total_row is True.",
    )
    columns: list[ColumnTag] = Field(
        default_factory=list,
        description="Column-level semantic classifications for every column in the table.",
    )


class TableClassificationBatch(BaseModel):
    """Output schema for API Call 1: semantic classification of all tables in a paper."""

    model_config = ConfigDict(extra="forbid")

    tables: list[TableMetadata] = Field(
        default_factory=list,
        description="Semantic classifications for every parsed table in reading order.",
    )


ClaimValueRole = Literal[
    "central_value",
    "stat_uncertainty",
    "syst_uncertainty",
    "total_uncertainty",
    "count",
]


class QuantitativeClaim(BaseModel):
    """Structured quantitative claim extracted from prose (API Call 2)."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., description="Unique identifier such as 'C1', 'C2'.")
    source_section: str = Field(..., description="Section name, e.g. 'Abstract' or 'Results'.")
    sentence_ref: str = Field(..., description="Sentence reference tag, e.g. 'S14'.")
    exact_quote: str = Field(..., description="Verbatim excerpt containing the claimed number.")
    entity_or_model: str = Field(
        ...,
        description="Entity, model, parameter, or channel name (e.g., 'Ditto', 'a_tau', 'signal_yield').",
    )
    metric_name: str = Field(..., description="Metric or quantity name (e.g., 'Accuracy', 'Events').")
    claimed_value: float = Field(
        ...,
        description="Numeric value as stated (mantissa if power_of_10 != 0).",
    )
    claimed_uncertainty: Optional[float] = Field(
        default=None,
        description="Reported uncertainty (+/- value) in the same scale as claimed_value.",
    )
    power_of_10: int = Field(
        default=0,
        description="Explicit power-of-10 exponent (e.g., -9 for 10^-9); 0 if unscaled.",
    )
    target_table_id: Optional[str] = Field(
        default=None,
        description="Referenced table identifier if a single cell directly corresponds to the claim (e.g., 'Table 3' or 'Table II'); null otherwise.",
    )
    target_row_label: Optional[str] = Field(
        default=None,
        description="Exact row identifier in the target table (e.g., 'This work', 'Total', 'Sum', or specific tag/model name).",
    )
    value_role: ClaimValueRole = Field(
        default="central_value",
        description="Role of claimed_value: central_value, stat_uncertainty, syst_uncertainty, total_uncertainty, or count.",
    )
    is_comparative_claim: bool = Field(
        default=False,
        description="True for comparative statements (e.g., 'beats all baselines', 'matches trained-base').",
    )


class ScopeAlignmentCheck(BaseModel):
    """Comparison of a headline Abstract claim against Results/Discussion/Appendix text."""

    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(..., description="Unique identifier such as 'A1'.")
    abstract_quote: str = Field(..., description="Verbatim quote from the Abstract or Summary.")
    body_section: str = Field(..., description="Body or Appendix section where conflicting scope appears.")
    body_quote: str = Field(..., description="Verbatim quote from the body/appendix showing drift or caveat.")
    target_table_id: Optional[str] = Field(
        default=None,
        description="Related table identifier if applicable (e.g., 'Table 12').",
    )
    is_contradiction: bool = Field(
        ...,
        description="True if the Abstract headline overstates, omits a critical scope qualifier, or contradicts the body.",
    )
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        default="HIGH",
        description="Confidence level in the scope/headline alignment verdict.",
    )
    explanation: str = Field(..., description="Concise explanation of the alignment or drift.")


class ProseClaimBatch(BaseModel):
    """Output schema for API Call 2: quantitative prose claims and abstract/body alignment."""

    model_config = ConfigDict(extra="forbid")

    claims: list[QuantitativeClaim] = Field(
        default_factory=list,
        description="All verifiable quantitative claims extracted from the paper prose.",
    )
    abstract_body_alignment: list[ScopeAlignmentCheck] = Field(
        default_factory=list,
        description="Checks comparing headline Abstract claims against body/appendix results.",
    )
