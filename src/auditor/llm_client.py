"""Google GenAI wrapper with strict 2-call batching, exponential backoff, and model fallback."""

from __future__ import annotations

import os
import time
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from auditor.ingest import ParsedPaper
from auditor.schemas import ProseClaimBatch, TableClassificationBatch

T = TypeVar("T", bound=BaseModel)

DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL = "gemini-3.8-flash"

_FORBIDDEN_SCHEMA_KEYS = frozenset({"additionalProperties", "additional_properties", "$schema"})

TABLE_CLASSIFICATION_SYSTEM_PROMPT = """\
You are a research paper table schema classifier.
STRICT RULE: NEVER perform arithmetic, sums, or numeric comparisons. Your ONLY job is semantic tagging.

For every parsed table provided:
1. Identify whether the table has a summary/total row (`has_total_row`, `total_row_index` as 0-based index into data rows).
2. Classify each column into one of:
   - `partition_pct`: Mutually exclusive percentages of a whole that should sum to 100%.
   - `quadrature_error`: Independent systematic/statistical uncertainties combined via sqrt(sum(x_i^2)).
   - `linear_sum`: Additive counts, budgets, or breakdowns summed linearly into a total.
   - `independent_metric`: Standalone benchmark scores across models/conditions (e.g., Accuracy, F1, BLEU, latency, physical constants) — NEVER summed.
   - `stat_test`: Test statistics (t, F, r, chi^2, z) or p-values.
   - `identifier_or_text`: Model names, dataset names, categories, or non-numeric labels.
"""

PROSE_EXTRACTION_SYSTEM_PROMPT = """\
You are a research paper quantitative claim extractor and scope-alignment auditor.
STRICT RULE: NEVER perform arithmetic or verify math yourself. Extract exact reported numbers and quotes verbatim.

Your tasks:
1. Extract every verifiable quantitative claim from the Abstract and body sections into `claims`:
   - Record exact `source_section`, `sentence_ref` (e.g., "S14"), `exact_quote`, `entity_or_model`, `metric_name`, `claimed_value`, `claimed_uncertainty`, `power_of_10`, `target_table_id` (e.g., "Table 3" or "Table II"), `target_row_label`, `value_role`, and `is_comparative_claim`.
   - Set `target_row_label` to the exact row identifier in the target table (e.g., "This work", "Total", "Sum", or a specific tag/model/channel name).
   - Set `value_role` accurately to one of: `"central_value"`, `"stat_uncertainty"`, `"syst_uncertainty"`, `"total_uncertainty"`, or `"count"`. Never label an uncertainty value as `"central_value"`.
   - When a paper compares its result against prior work in a summary table, set `target_row_label` to "This work" (or the current paper's row), never to a prior experiment's row. If no single table cell directly corresponds to the claim, set `target_table_id = null`.
2. Populate `abstract_body_alignment` by comparing headline claims in the Abstract/Summary against Results, Discussion, and Appendix text/tables for scope drift (e.g., Abstract claiming parity or superiority without noting oracle tuning, subset filtering, or contradicting appendix results).
"""


def _clean_schema(schema: Any) -> Any:
    """Recursively remove 'additionalProperties', 'additional_properties', and '$schema' keys.

    Handles arbitrarily nested dicts and lists including 'properties', 'items', '$defs',
    and 'anyOf'/'oneOf' blocks emitted by Pydantic v2's model_json_schema().
    """
    if isinstance(schema, dict):
        return {
            key: _clean_schema(value)
            for key, value in schema.items()
            if key not in _FORBIDDEN_SCHEMA_KEYS
        }
    if isinstance(schema, list):
        return [_clean_schema(item) for item in schema]
    return schema


class AuditTelemetry(BaseModel):
    """Telemetry tracked across the Gemini API calls for the final report footer."""

    primary_model: str = DEFAULT_PRIMARY_MODEL
    fallback_model: str = DEFAULT_FALLBACK_MODEL
    model_used: str = DEFAULT_PRIMARY_MODEL
    api_calls_made: int = 0
    api_calls_planned: int = 2
    prompt_tokens: int = 0
    output_tokens: int = 0
    tokens_used: int = 0
    fallback_triggered: bool = False
    retries_performed: int = 0


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429, RESOURCE_EXHAUSTED, or quota errors from google-genai exceptions."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "RESOURCEEXHAUSTED",
            "QUOTA",
            "RATE LIMIT",
            "RATE_LIMIT",
            "TOO MANY REQUESTS",
        )
    )


def _format_tables_for_prompt(paper: ParsedPaper) -> str:
    """Serialize parsed tables compactly for API Call 1."""
    blocks: list[str] = []
    for tbl in paper.tables:
        lines = [
            f"### {tbl.table_id} (Roman: {tbl.roman_id}, Label: {tbl.label or 'none'}, Appendix: {tbl.in_appendix})",
            f"Caption: {tbl.caption}",
            "Headers: " + " | ".join(f"[{i}] {h}" for i, h in enumerate(tbl.headers)),
            "Rows:",
        ]
        for r_idx, row in enumerate(tbl.rows[:40]):
            row_str = " | ".join(cell.clean_text or "<EMPTY>" for cell in row)
            lines.append(f"  Row {r_idx}: {row_str}")
        if len(tbl.rows) > 40:
            lines.append(f"  ... ({len(tbl.rows) - 40} additional rows truncated)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _format_prose_for_prompt(paper: ParsedPaper) -> str:
    """Serialize numbered prose sentences and table catalog (including row labels) for API Call 2."""
    table_index_lines: list[str] = []
    for t in paper.tables:
        row_labels = [r[0].clean_text for r in t.rows[:25] if r and r[0].clean_text]
        rows_preview = f" | Rows: {', '.join(row_labels)}" if row_labels else ""
        table_index_lines.append(
            f"- {t.table_id} ({t.roman_id}, label={t.label or 'none'}): {t.caption}{rows_preview}"
        )
    sentence_lines = [
        f"[{s.sentence_ref} | {s.section}] {s.text}"
        for s in paper.sentences
    ]
    return (
        "## Parsed Tables Index\n"
        + ("\n".join(table_index_lines) if table_index_lines else "(No tables parsed)")
        + "\n\n## Numbered Manuscript Sentences\n"
        + "\n".join(sentence_lines)
    )


class GeminiAuditClient:
    """Wrapper over google-genai with explicit api_key support, 2-call batching, backoff, and fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.5,
        client: Any = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.primary_model = primary_model or os.getenv("AUDITOR_PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL)
        self.fallback_model = fallback_model or os.getenv("AUDITOR_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn
        self.telemetry = AuditTelemetry(
            primary_model=self.primary_model,
            fallback_model=self.fallback_model,
            model_used=self.primary_model,
        )

        if client is not None:
            self._client = client
        else:
            resolved_key = (api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
            if not resolved_key:
                raise ValueError(
                    "A Gemini API key is required. Pass api_key directly or set GEMINI_API_KEY."
                )
            from google import genai  # type: ignore[import-not-found]

            self._client = genai.Client(api_key=resolved_key)

    def _build_config(self, system_instruction: str, schema: Type[T], thinking_level: str) -> Any:
        """Build GenerateContentConfig with cleaned JSON schema (stripped of additionalProperties)."""
        cleaned_schema = _clean_schema(schema.model_json_schema())
        try:
            from google.genai import types  # type: ignore[import-not-found]

            thinking_cfg = None
            if hasattr(types, "ThinkingConfig"):
                try:
                    thinking_cfg = types.ThinkingConfig(thinking_level=thinking_level)
                except Exception:
                    thinking_cfg = None

            base_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "response_mime_type": "application/json",
                "temperature": 0.0,
            }
            if thinking_cfg is not None:
                base_kwargs["thinking_config"] = thinking_cfg

            try:
                return types.GenerateContentConfig(
                    response_json_schema=cleaned_schema,
                    **base_kwargs,
                )
            except (TypeError, ValueError):
                return types.GenerateContentConfig(
                    response_schema=cleaned_schema,
                    **base_kwargs,
                )
        except ImportError:
            return {
                "system_instruction": system_instruction,
                "response_mime_type": "application/json",
                "response_json_schema": cleaned_schema,
                "thinking_level": thinking_level,
                "temperature": 0.0,
            }

    def _record_usage(self, response: Any, model_name: str) -> None:
        self.telemetry.api_calls_made += 1
        self.telemetry.model_used = model_name
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            prompt_t = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_t = int(getattr(usage, "candidates_token_count", 0) or 0)
            total_t = int(getattr(usage, "total_token_count", 0) or (prompt_t + out_t))
            self.telemetry.prompt_tokens += prompt_t
            self.telemetry.output_tokens += out_t
            self.telemetry.tokens_used += total_t

    def _parse_response(self, response: Any, schema: Type[T]) -> T:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("Empty response text received from Gemini API.")
        return schema.model_validate_json(text)

    def _call_structured(
        self,
        prompt: str,
        system_instruction: str,
        schema: Type[T],
        thinking_level: str,
    ) -> T:
        """Execute one structured-output call with exponential backoff and automatic fallback."""
        config = self._build_config(system_instruction, schema, thinking_level)
        current_model = self.fallback_model if self.telemetry.fallback_triggered else self.primary_model

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config=config,
                )
                self._record_usage(response, current_model)
                return self._parse_response(response, schema)
            except Exception as exc:
                last_exc = exc
                if _is_quota_or_rate_limit_error(exc) and current_model != self.fallback_model:
                    self.telemetry.fallback_triggered = True
                    current_model = self.fallback_model
                    self.telemetry.retries_performed += 1
                    self._sleep(self.base_backoff_seconds)
                    continue

                if attempt < self.max_retries:
                    self.telemetry.retries_performed += 1
                    delay = self.base_backoff_seconds * (2**attempt)
                    self._sleep(delay)
                    continue
                break

        assert last_exc is not None
        raise last_exc

    def classify_tables(self, paper: ParsedPaper) -> TableClassificationBatch:
        """API Call 1 (thinking_level='LOW'): Classify every parsed table's columns."""
        if not paper.tables:
            return TableClassificationBatch(tables=[])
        prompt = (
            f"Classify all {len(paper.tables)} tables from arXiv paper {paper.arxiv_id}.\n\n"
            + _format_tables_for_prompt(paper)
        )
        return self._call_structured(
            prompt=prompt,
            system_instruction=TABLE_CLASSIFICATION_SYSTEM_PROMPT,
            schema=TableClassificationBatch,
            thinking_level="LOW",
        )

    def extract_prose_claims(self, paper: ParsedPaper) -> ProseClaimBatch:
        """API Call 2 (thinking_level='MEDIUM'): Extract quantitative claims & scope alignment."""
        if not paper.sentences:
            return ProseClaimBatch(claims=[], abstract_body_alignment=[])
        prompt = (
            f"Extract verifiable quantitative claims and Abstract-vs-Body scope alignment checks "
            f"for arXiv paper {paper.arxiv_id}.\n\n"
            + _format_prose_for_prompt(paper)
        )
        return self._call_structured(
            prompt=prompt,
            system_instruction=PROSE_EXTRACTION_SYSTEM_PROMPT,
            schema=ProseClaimBatch,
            thinking_level="MEDIUM",
        )
