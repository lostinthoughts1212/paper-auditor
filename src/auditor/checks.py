"""Deterministic math, statistical, citation, and hygiene verification engine.

100% of arithmetic, sums, quadrature error propagation, percentage partitions,
rounding-aware comparisons, scipy.stats p-value recalculations, and GRIM checks
are executed deterministically in Python.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field
from scipy import stats

from auditor.ingest import (
    ParsedCell,
    ParsedPaper,
    ParsedTable,
    detect_total_row_index,
    roman_to_int,
)
from auditor.schemas import (
    ColumnSemanticType,
    ProseClaimBatch,
    QuantitativeClaim,
    TableClassificationBatch,
    TableMetadata,
)

_UNCERTAINTY_ROLES = frozenset({"stat_uncertainty", "syst_uncertainty", "total_uncertainty"})
_UNCERTAINTY_HEADER_REGEX = re.compile(
    r"(?:uncert|error|err\b|syst|stat|sigma|σ|±|\\pm|\bstd\b|\bsd\b)",
    flags=re.IGNORECASE,
)


class FindingSeverity(str, Enum):
    """Report grouping severity levels."""

    CRITICAL_DISCREPANCY = "CRITICAL_DISCREPANCY"
    SCOPE_AND_CITATION = "SCOPE_AND_CITATION"


class AuditFinding(BaseModel):
    """Single deterministic audit finding."""

    rule_id: str
    severity: FindingSeverity
    title: str
    location: str
    details: str
    math_receipt: Optional[str] = None


class SkippedRule(BaseModel):
    """Explicit record of an intentionally skipped check so silent failures are impossible."""

    rule_id: str
    target: str
    reason: str


class AuditResult(BaseModel):
    """Complete deterministic verification output for a paper."""

    arxiv_id: str
    findings: list[AuditFinding] = Field(default_factory=list)
    skipped_rules: list[SkippedRule] = Field(default_factory=list)
    claim_statuses: dict[str, str] = Field(default_factory=dict)
    tables_parsed: int = 0
    claims_extracted: int = 0


def _normalize_token(text: str) -> str:
    """Normalize entity/metric names for robust matching (e.g., $a_{\\tau}$ -> atau)."""
    s = text.lower()
    s = s.replace("\\", "").replace("$", "").replace("{", "").replace("}", "")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _token_overlap_score(query: str, candidate: str) -> float:
    """Compute token similarity between a claim entity/metric and a table cell/header."""
    q_norm = _normalize_token(query)
    c_norm = _normalize_token(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    q_compact = q_norm.replace(" ", "")
    c_compact = c_norm.replace(" ", "")
    if q_compact == c_compact:
        return 0.98
    if q_compact in c_compact or c_compact in q_compact:
        return 0.85
    q_tokens = set(q_norm.split())
    c_tokens = set(c_norm.split())
    inter = q_tokens & c_tokens
    if not inter:
        return 0.0
    return len(inter) / max(len(q_tokens), 1) * 0.8


def _resolve_table(paper: ParsedPaper, target_table_id: Optional[str]) -> Optional[ParsedTable]:
    """Resolve 'Table 3', 'Table II', 'Tab. 2', or '\\label{tab:...}' to a ParsedTable."""
    if not target_table_id:
        return None
    raw = target_table_id.strip()
    low = raw.lower()

    for t in paper.tables:
        if t.label and t.label.lower() == low:
            return t
        if t.table_id.lower() == low or t.roman_id.lower() == low:
            return t

    m_arabic = re.search(r"(\d+)", raw)
    if m_arabic:
        num = int(m_arabic.group(1))
        for t in paper.tables:
            if t.table_index == num:
                return t

    m_roman = re.search(r"\b([IVXLCDM]+)\b", raw, flags=re.IGNORECASE)
    if m_roman:
        num = roman_to_int(m_roman.group(1))
        if num is not None:
            for t in paper.tables:
                if t.table_index == num:
                    return t

    return None


def _claimed_decimal_places(claim: QuantitativeClaim) -> int:
    """Estimate reported decimal places from exact_quote or claimed_value."""
    candidates = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", claim.exact_quote)
    best_dec: Optional[int] = None
    best_diff = float("inf")
    for cand in candidates:
        clean = cand.replace(",", "")
        try:
            v = float(clean)
        except ValueError:
            continue
        diff = abs(v - claim.claimed_value)
        if diff < best_diff:
            best_diff = diff
            best_dec = len(clean.split(".")[1]) if "." in clean else 0
    if best_dec is not None and best_diff <= max(1e-6, abs(claim.claimed_value) * 1e-4):
        return best_dec

    s = f"{claim.claimed_value:.10f}".rstrip("0").rstrip(".")
    return len(s.split(".")[1]) if "." in s else 0


def _rounding_tolerance_for_decimals(decimal_places: int, power_of_10: int = 0) -> float:
    """Half-ULP rounding tolerance scaled by power_of_10."""
    base_tol = 0.5 * (10.0 ** (-decimal_places)) + 1e-9
    return base_tol * (10.0 ** power_of_10)


def _match_claim_to_cell(
    claim: QuantitativeClaim,
    table: ParsedTable,
) -> Optional[tuple[int, int, ParsedCell]]:
    """Locate the (row_idx, col_idx, ParsedCell) in table corresponding to a claim.

    Strictly requires a row-label match (never defaults to an arbitrary row index).
    """
    if not table.rows:
        return None

    row_scores: list[tuple[float, int]] = []
    if claim.target_row_label and claim.target_row_label.strip():
        # Strict targeting against explicit target_row_label
        target_lbl = claim.target_row_label.strip()
        for r_idx, row in enumerate(table.rows):
            best_r = 0.0
            for c_idx, cell in enumerate(row):
                if cell.numeric_value is None or c_idx == 0:
                    score = _token_overlap_score(target_lbl, cell.clean_text)
                    if score > best_r:
                        best_r = score
            row_scores.append((best_r, r_idx))
    else:
        # Fallback when target_row_label is not specified: still require explicit entity/metric row match
        for r_idx, row in enumerate(table.rows):
            best_r = 0.0
            for c_idx, cell in enumerate(row):
                if cell.numeric_value is None or c_idx == 0:
                    score = max(
                        _token_overlap_score(claim.entity_or_model, cell.clean_text),
                        _token_overlap_score(claim.metric_name, cell.clean_text),
                    )
                    if score > best_r:
                        best_r = score
            row_scores.append((best_r, r_idx))

    row_scores.sort(reverse=True)
    top_row_score = row_scores[0][0] if row_scores else 0.0

    # NEVER default to an arbitrary row when no row label fuzzy-matches!
    if top_row_score < 0.4:
        return None

    candidate_rows = [r_idx for score, r_idx in row_scores if score >= max(0.4, top_row_score - 0.05)]

    # Score columns by metric_name (or entity_or_model) against headers
    col_scores: list[tuple[float, int]] = []
    for c_idx, header in enumerate(table.headers):
        s_metric = _token_overlap_score(claim.metric_name, header)
        s_entity = _token_overlap_score(claim.entity_or_model, header)
        col_scores.append((max(s_metric, s_entity), c_idx))
    col_scores.sort(reverse=True)
    top_col_score = col_scores[0][0] if col_scores else 0.0
    candidate_cols = (
        [c_idx for score, c_idx in col_scores if score >= max(0.4, top_col_score - 0.05)]
        if top_col_score >= 0.4
        else list(range(len(table.headers)))
    )

    claimed_scaled = claim.claimed_value * (10.0 ** claim.power_of_10)
    is_unc_role = claim.value_role in _UNCERTAINTY_ROLES
    best_match: Optional[tuple[float, int, int, ParsedCell]] = None

    for r_idx in candidate_rows:
        row = table.rows[r_idx]
        for c_idx in candidate_cols:
            if c_idx >= len(row):
                continue
            cell = row[c_idx]
            header_text = table.headers[c_idx] if c_idx < len(table.headers) else ""

            if is_unc_role:
                if cell.uncertainty is not None:
                    target_num = cell.uncertainty
                elif cell.numeric_value is not None and _UNCERTAINTY_HEADER_REGEX.search(header_text):
                    target_num = cell.numeric_value
                else:
                    continue
            else:
                if cell.numeric_value is None:
                    continue
                target_num = cell.numeric_value

            cell_scaled = target_num * (10.0 ** cell.power_of_10)
            diff_scaled = abs(claimed_scaled - cell_scaled)
            diff_mantissa = abs(claim.claimed_value - target_num)
            effective_diff = (
                min(diff_scaled, diff_mantissa)
                if (cell.power_of_10 == 0 and claim.power_of_10 != 0)
                else diff_scaled
            )
            if best_match is None or effective_diff < best_match[0]:
                best_match = (effective_diff, r_idx, c_idx, cell)

    if best_match is None:
        return None
    return best_match[1], best_match[2], best_match[3]


def check_prose_table_mismatch(
    paper: ParsedPaper,
    claim_batch: ProseClaimBatch,
) -> tuple[list[AuditFinding], list[SkippedRule], dict[str, str]]:
    """Rule 1: Verify quantitative prose claims against referenced table cells."""
    findings: list[AuditFinding] = []
    skipped: list[SkippedRule] = []
    statuses: dict[str, str] = {}

    for claim in claim_batch.claims:
        if not claim.target_table_id:
            statuses[claim.claim_id] = "UNLINKED"
            skipped.append(
                SkippedRule(
                    rule_id="PROSE_TABLE_MISMATCH",
                    target=f"{claim.claim_id} ({claim.sentence_ref})",
                    reason="No target_table_id linked to claim.",
                )
            )
            continue

        table = _resolve_table(paper, claim.target_table_id)
        if table is None:
            statuses[claim.claim_id] = "TABLE_NOT_FOUND"
            skipped.append(
                SkippedRule(
                    rule_id="PROSE_TABLE_MISMATCH",
                    target=f"{claim.claim_id} -> {claim.target_table_id}",
                    reason=f"Target table '{claim.target_table_id}' not found in parsed tables.",
                )
            )
            continue

        matched = _match_claim_to_cell(claim, table)
        if matched is None:
            statuses[claim.claim_id] = "CELL_NOT_LOCATED"
            row_hint = claim.target_row_label or claim.entity_or_model
            skipped.append(
                SkippedRule(
                    rule_id="PROSE_TABLE_MISMATCH",
                    target=f"{claim.claim_id} -> {table.table_id}",
                    reason=(
                        f"No row/cell matched target_row_label='{row_hint}', "
                        f"metric='{claim.metric_name}', value_role='{claim.value_role}'."
                    ),
                )
            )
            continue

        r_idx, c_idx, cell = matched
        header_text = table.headers[c_idx] if c_idx < len(table.headers) else ""

        # Extract the role-appropriate numeric value from the matched cell
        if claim.value_role in _UNCERTAINTY_ROLES:
            if cell.uncertainty is not None:
                raw_table_num = cell.uncertainty
            elif cell.numeric_value is not None and _UNCERTAINTY_HEADER_REGEX.search(header_text):
                raw_table_num = cell.numeric_value
            else:
                statuses[claim.claim_id] = "ROLE_SKIPPED"
                skipped.append(
                    SkippedRule(
                        rule_id="PROSE_TABLE_MISMATCH",
                        target=f"{claim.claim_id} -> {table.table_id}",
                        reason=(
                            f"value_role='{claim.value_role}' cannot be compared against central-value "
                            f"cell '{cell.clean_text}' without an uncertainty component."
                        ),
                    )
                )
                continue
        else:
            if cell.numeric_value is None:
                statuses[claim.claim_id] = "CELL_NOT_LOCATED"
                continue
            raw_table_num = cell.numeric_value

        scale_in_header_or_caption = bool(
            re.search(rf"10\s*\^?\s*\{{?{claim.power_of_10}\}}?", header_text + " " + table.caption)
        )
        if cell.power_of_10 == 0 and claim.power_of_10 != 0 and scale_in_header_or_caption:
            effective_cell_pow = claim.power_of_10
        elif (
            cell.power_of_10 == 0
            and claim.power_of_10 != 0
            and abs(claim.claimed_value - raw_table_num)
            < abs(claim.claimed_value * (10.0 ** claim.power_of_10) - raw_table_num)
        ):
            effective_cell_pow = claim.power_of_10
        else:
            effective_cell_pow = cell.power_of_10

        claimed_val = claim.claimed_value * (10.0 ** claim.power_of_10)
        table_val = raw_table_num * (10.0 ** effective_cell_pow)

        claim_dec = _claimed_decimal_places(claim)
        cell_dec = cell.decimal_places if cell.decimal_places is not None else 0
        min_dec = min(claim_dec, cell_dec)
        tol = _rounding_tolerance_for_decimals(min_dec, power_of_10=min(claim.power_of_10, effective_cell_pow))

        diff = abs(claimed_val - table_val)
        if diff > tol:
            statuses[claim.claim_id] = "MISMATCH"
            row_label_actual = table.rows[r_idx][0].clean_text if table.rows[r_idx] else f"row {r_idx}"
            findings.append(
                AuditFinding(
                    rule_id="PROSE_TABLE_MISMATCH",
                    severity=FindingSeverity.CRITICAL_DISCREPANCY,
                    title=(
                        f"Prose vs {table.table_id} mismatch for '{claim.entity_or_model}' "
                        f"({claim.metric_name}, role={claim.value_role})"
                    ),
                    location=(
                        f"{claim.source_section} ({claim.sentence_ref}) vs {table.table_id} "
                        f"[row {r_idx} ('{row_label_actual}'), col {c_idx}: {header_text}]"
                    ),
                    details=(
                        f"Prose quotes \"{claim.exact_quote}\" (value={claimed_val:g}), "
                        f"but {table.table_id} reports '{cell.clean_text}' (value={table_val:g})."
                    ),
                    math_receipt=(
                        f"abs({claimed_val:g} - {table_val:g}) = {diff:g} > "
                        f"rounding_tol={tol:g} (min_decimals={min_dec})"
                    ),
                )
            )
        else:
            statuses[claim.claim_id] = "MATCH"

    return findings, skipped, statuses


def check_typed_column_math(
    paper: ParsedPaper,
    table_batch: TableClassificationBatch,
) -> tuple[list[AuditFinding], list[SkippedRule]]:
    """Rule 2: Run semantic-type-governed deterministic math checks on table columns."""
    findings: list[AuditFinding] = []
    skipped: list[SkippedRule] = []

    meta_by_table: dict[int, TableMetadata] = {}
    for tm in table_batch.tables:
        resolved = _resolve_table(paper, tm.table_id)
        if resolved is not None:
            meta_by_table[resolved.table_index] = tm

    for table in paper.tables:
        meta = meta_by_table.get(table.table_index)
        if meta is None:
            skipped.append(
                SkippedRule(
                    rule_id="TYPED_COLUMN_MATH",
                    target=table.table_id,
                    reason="No TableMetadata returned from classifier.",
                )
            )
            continue

        # Deterministic fallback for total_row_index if Gemini omitted or mis-indexed it
        total_idx: Optional[int] = (
            meta.total_row_index
            if (meta.has_total_row and meta.total_row_index is not None and 0 <= meta.total_row_index < len(table.rows))
            else None
        )
        if total_idx is None:
            total_idx = detect_total_row_index(table)

        for col_tag in meta.columns:
            c_idx = col_tag.col_index
            stype = col_tag.semantic_type

            if stype == ColumnSemanticType.independent_metric:
                skipped.append(
                    SkippedRule(
                        rule_id="TYPED_COLUMN_MATH",
                        target=f"{table.table_id} col {c_idx} ({col_tag.header_name})",
                        reason="independent_metric — summation intentionally skipped.",
                    )
                )
                continue

            if stype in (ColumnSemanticType.identifier_or_text, ColumnSemanticType.stat_test):
                skipped.append(
                    SkippedRule(
                        rule_id="TYPED_COLUMN_MATH",
                        target=f"{table.table_id} col {c_idx} ({col_tag.header_name})",
                        reason=f"{stype.value} — non-additive column type.",
                    )
                )
                continue

            col_cells: list[tuple[int, ParsedCell]] = []
            for r_idx, row in enumerate(table.rows):
                if c_idx < len(row) and row[c_idx].numeric_value is not None:
                    col_cells.append((r_idx, row[c_idx]))

            if not col_cells:
                continue

            if stype == ColumnSemanticType.partition_pct:
                component_cells = [
                    (r, c) for r, c in col_cells if total_idx is None or r != total_idx
                ]
                if not component_cells:
                    continue
                vals = [c.numeric_value for _, c in component_cells if c.numeric_value is not None]
                total_sum = sum(vals)
                tol = 0.05 * len(vals)
                diff = abs(total_sum - 100.0)
                if diff > tol:
                    findings.append(
                        AuditFinding(
                            rule_id="TYPED_COLUMN_MATH",
                            severity=FindingSeverity.CRITICAL_DISCREPANCY,
                            title=f"{table.table_id} column '{col_tag.header_name}' percentage partition does not sum to 100%",
                            location=f"{table.table_id} [col {c_idx}: {col_tag.header_name}]",
                            details=(
                                f"Column classified as partition_pct sums to {total_sum:.4f}% across {len(vals)} rows."
                            ),
                            math_receipt=(
                                f"sum({vals}) = {total_sum:.6g}; abs({total_sum:.6g} - 100.0) = {diff:.6g} > "
                                f"tol=0.05 * {len(vals)} = {tol:.6g}"
                            ),
                        )
                    )

            elif stype == ColumnSemanticType.linear_sum:
                if total_idx is None or total_idx >= len(table.rows) or c_idx >= len(table.rows[total_idx]):
                    skipped.append(
                        SkippedRule(
                            rule_id="TYPED_COLUMN_MATH",
                            target=f"{table.table_id} col {c_idx} ({col_tag.header_name})",
                            reason="linear_sum column has no valid total_row_index.",
                        )
                    )
                    continue
                total_cell = table.rows[total_idx][c_idx]
                if total_cell.numeric_value is None:
                    continue
                above_cells = [c for r, c in col_cells if r < total_idx and c.numeric_value is not None]
                if not above_cells:
                    continue
                vals = [c.numeric_value * (10.0 ** c.power_of_10) for c in above_cells if c.numeric_value is not None]
                total_val = total_cell.numeric_value * (10.0 ** total_cell.power_of_10)
                calc_sum = sum(vals)
                min_dec = min((c.decimal_places or 0) for c in above_cells + [total_cell])
                tol = _rounding_tolerance_for_decimals(min_dec) * max(1, len(vals))
                diff = abs(calc_sum - total_val)
                if diff > tol:
                    findings.append(
                        AuditFinding(
                            rule_id="TYPED_COLUMN_MATH",
                            severity=FindingSeverity.CRITICAL_DISCREPANCY,
                            title=f"{table.table_id} column '{col_tag.header_name}' linear sum mismatch",
                            location=f"{table.table_id} [col {c_idx}: {col_tag.header_name}, total row {total_idx}]",
                            details=(
                                f"Sum of {len(vals)} rows above total is {calc_sum:g}, "
                                f"but reported total row is {total_val:g}."
                            ),
                            math_receipt=(
                                f"sum({vals}) = {calc_sum:g}; abs({calc_sum:g} - {total_val:g}) = {diff:g} > tol={tol:g}"
                            ),
                        )
                    )

            elif stype == ColumnSemanticType.quadrature_error:
                if total_idx is None or total_idx >= len(table.rows) or c_idx >= len(table.rows[total_idx]):
                    skipped.append(
                        SkippedRule(
                            rule_id="TYPED_COLUMN_MATH",
                            target=f"{table.table_id} col {c_idx} ({col_tag.header_name})",
                            reason="quadrature_error column has no valid total_row_index.",
                        )
                    )
                    continue
                total_cell = table.rows[total_idx][c_idx]
                if total_cell.numeric_value is None:
                    continue
                above_cells = [c for r, c in col_cells if r < total_idx and c.numeric_value is not None]
                if not above_cells:
                    continue
                vals = [c.numeric_value * (10.0 ** c.power_of_10) for c in above_cells if c.numeric_value is not None]
                total_val = total_cell.numeric_value * (10.0 ** total_cell.power_of_10)
                calc_quad = math.sqrt(sum(x * x for x in vals))
                min_dec = min((c.decimal_places or 0) for c in above_cells + [total_cell])
                tol = _rounding_tolerance_for_decimals(min_dec) * max(1.5, math.sqrt(len(vals)))
                diff = abs(calc_quad - total_val)
                if diff > tol:
                    findings.append(
                        AuditFinding(
                            rule_id="TYPED_COLUMN_MATH",
                            severity=FindingSeverity.CRITICAL_DISCREPANCY,
                            title=f"{table.table_id} column '{col_tag.header_name}' quadrature error mismatch",
                            location=f"{table.table_id} [col {c_idx}: {col_tag.header_name}, total row {total_idx}]",
                            details=(
                                f"Quadrature combination sqrt(sum(x^2)) = {calc_quad:.6g}, "
                                f"but reported total row is {total_val:g}."
                            ),
                            math_receipt=(
                                f"sqrt(sum(x^2 for x in {vals})) = {calc_quad:.6g}; "
                                f"abs({calc_quad:.6g} - {total_val:g}) = {diff:.6g} > tol={tol:.6g}"
                            ),
                        )
                    )

    return findings, skipped


def _is_table_cited(table: ParsedTable, prose_text: str) -> bool:
    """Return True if a table is referenced by \\ref{label} or literal Table N / Table Roman."""
    if table.label:
        escaped_lbl = re.escape(table.label)
        if re.search(
            rf"\\(?:ref|autoref|cref|Cref|tabref|pageref|nameref)\s*\{{[^}}]*\b{escaped_lbl}\b[^}}]*\}}",
            prose_text,
        ):
            return True

    n = table.table_index
    roman = table.roman_id.split()[-1]
    if re.search(rf"\b(?:Tables?|Tabs?\.?)\s*[~ ]*\b{n}\b", prose_text, flags=re.IGNORECASE):
        return True
    if re.search(rf"\b(?:Tables?|Tabs?\.?)\s*[~ ]*\b{re.escape(roman)}\b", prose_text):
        return True

    for m in re.finditer(r"\bTables?\s*[~ ]*(\d+)\s*(?:--|–|-|to)\s*(\d+)\b", prose_text, flags=re.IGNORECASE):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= n <= hi:
            return True

    return False


_PLACEHOLDER_PATTERNS = [
    (r"\bTODO\b", "TODO"),
    (r"\bFIXME\b", "FIXME"),
    (r"\[CITE\]", "[CITE]"),
    (r"\?\?\?", "???"),
    (r"\billustrative\b", "illustrative"),
    (r"\bfill\s+in\b", "fill in"),
]


def check_structural_and_hygiene(
    paper: ParsedPaper,
    table_batch: TableClassificationBatch,
) -> list[AuditFinding]:
    """Rule 3: Check uncited tables, empty cells in numeric columns, and placeholder artifacts."""
    findings: list[AuditFinding] = []
    prose_corpus = paper.abstract + "\n" + paper.body_without_tables

    for table in paper.tables:
        if not _is_table_cited(table, prose_corpus):
            findings.append(
                AuditFinding(
                    rule_id="TABLE_UNCITED",
                    severity=FindingSeverity.SCOPE_AND_CITATION,
                    title=f"Uncited table: {table.table_id}" + (f" (\\label{{{table.label}}})" if table.label else ""),
                    location=f"{table.table_id}" + (" (Appendix)" if table.in_appendix else ""),
                    details=(
                        f"{table.table_id} ('{table.caption[:100]}') is never referenced in the abstract or body prose "
                        f"via \\ref{{{table.label or '...'}}} or literal '{table.table_id}'."
                    ),
                )
            )

    meta_by_table = {
        _resolve_table(paper, tm.table_id).table_index: tm
        for tm in table_batch.tables
        if _resolve_table(paper, tm.table_id) is not None
    }
    numeric_types = {
        ColumnSemanticType.partition_pct,
        ColumnSemanticType.quadrature_error,
        ColumnSemanticType.linear_sum,
        ColumnSemanticType.independent_metric,
        ColumnSemanticType.stat_test,
    }
    for table in paper.tables:
        meta = meta_by_table.get(table.table_index)
        num_cols: set[int] = set()
        if meta is not None:
            num_cols = {ct.col_index for ct in meta.columns if ct.semantic_type in numeric_types}
        else:
            for c_idx in range(len(table.headers)):
                num_count = sum(1 for row in table.rows if c_idx < len(row) and row[c_idx].numeric_value is not None)
                if num_count >= 2:
                    num_cols.add(c_idx)

        for c_idx in sorted(num_cols):
            peer_numeric = sum(1 for row in table.rows if c_idx < len(row) and row[c_idx].numeric_value is not None)
            if peer_numeric == 0:
                continue
            for r_idx, row in enumerate(table.rows):
                if c_idx >= len(row):
                    continue
                if row[c_idx].is_empty:
                    hdr = table.headers[c_idx] if c_idx < len(table.headers) else f"col_{c_idx}"
                    row_label = row[0].clean_text if row else f"row {r_idx}"
                    findings.append(
                        AuditFinding(
                            rule_id="EMPTY_CELL",
                            severity=FindingSeverity.SCOPE_AND_CITATION,
                            title=f"Missing/dash value in numeric column '{hdr}' of {table.table_id}",
                            location=f"{table.table_id} [row {r_idx} ('{row_label}'), col {c_idx}: {hdr}]",
                            details=(
                                f"Cell is blank or dash ('{row[c_idx].raw_text.strip()}') while {peer_numeric} "
                                f"peer rows contain numeric values."
                            ),
                        )
                    )

    for sent in paper.sentences:
        for pat, label in _PLACEHOLDER_PATTERNS:
            if re.search(pat, sent.text, flags=re.IGNORECASE if label in ("illustrative", "fill in") else 0):
                findings.append(
                    AuditFinding(
                        rule_id="PLACEHOLDER_ARTIFACT",
                        severity=FindingSeverity.SCOPE_AND_CITATION,
                        title=f"Placeholder artifact '{label}' found in prose",
                        location=f"{sent.section} ({sent.sentence_ref})",
                        details=f"Matched '{label}' in: \"{sent.text[:160]}\"",
                    )
                )

    for table in paper.tables:
        for pat, label in _PLACEHOLDER_PATTERNS:
            flags = re.IGNORECASE if label in ("illustrative", "fill in") else 0
            if re.search(pat, table.caption, flags=flags):
                findings.append(
                    AuditFinding(
                        rule_id="PLACEHOLDER_ARTIFACT",
                        severity=FindingSeverity.SCOPE_AND_CITATION,
                        title=f"Placeholder artifact '{label}' found in {table.table_id} caption",
                        location=f"{table.table_id} caption",
                        details=f"Matched '{label}' in caption: \"{table.caption[:160]}\"",
                    )
                )
            for r_idx, row in enumerate(table.rows):
                for c_idx, cell in enumerate(row):
                    if re.search(pat, cell.clean_text, flags=flags):
                        findings.append(
                            AuditFinding(
                                rule_id="PLACEHOLDER_ARTIFACT",
                                severity=FindingSeverity.SCOPE_AND_CITATION,
                                title=f"Placeholder artifact '{label}' found in {table.table_id} cell",
                                location=f"{table.table_id} [row {r_idx}, col {c_idx}]",
                                details=f"Cell text: \"{cell.clean_text}\"",
                            )
                        )

    return findings


def _check_p_mismatch(
    stat_desc: str,
    location: str,
    recalc_p: float,
    op: str,
    reported_p: float,
) -> Optional[AuditFinding]:
    """Compare recalculated two-tailed p-value against reported p-value or bound."""
    if op == "=":
        diff = abs(recalc_p - reported_p)
        sig_flip = (reported_p < 0.05) != (recalc_p < 0.05)
        if diff > 0.005 or sig_flip:
            flip_note = " [SIGNIFICANCE FLIP at alpha=0.05]" if sig_flip else ""
            return AuditFinding(
                rule_id="STATISTICAL_AUDIT",
                severity=FindingSeverity.CRITICAL_DISCREPANCY,
                title=f"Recalculated p-value mismatch for {stat_desc}{flip_note}",
                location=location,
                details=(
                    f"Reported p = {reported_p:.4f}, but deterministic scipy.stats two-tailed "
                    f"recalculation yields p = {recalc_p:.4f}."
                ),
                math_receipt=(
                    f"{stat_desc} -> scipy two-tailed p = {recalc_p:.6f}; "
                    f"abs({recalc_p:.6f} - {reported_p:.6f}) = {diff:.6f} "
                    f"(threshold=0.005, sig_flip={sig_flip})"
                ),
            )
    elif op in ("<", "<="):
        if recalc_p > reported_p + 0.005 or (reported_p <= 0.05 and recalc_p >= 0.05):
            return AuditFinding(
                rule_id="STATISTICAL_AUDIT",
                severity=FindingSeverity.CRITICAL_DISCREPANCY,
                title=f"Reported p-value bound violated for {stat_desc}",
                location=location,
                details=(
                    f"Reported p {op} {reported_p:.4f}, but deterministic scipy.stats "
                    f"recalculation yields p = {recalc_p:.4f}."
                ),
                math_receipt=f"{stat_desc} -> scipy two-tailed p = {recalc_p:.6f} violates p {op} {reported_p:.6f}",
            )
    elif op in (">", ">="):
        if recalc_p < reported_p - 0.005 or (reported_p >= 0.05 and recalc_p < 0.05):
            return AuditFinding(
                rule_id="STATISTICAL_AUDIT",
                severity=FindingSeverity.CRITICAL_DISCREPANCY,
                title=f"Reported p-value bound violated for {stat_desc}",
                location=location,
                details=(
                    f"Reported p {op} {reported_p:.4f}, but deterministic scipy.stats "
                    f"recalculation yields p = {recalc_p:.4f}."
                ),
                math_receipt=f"{stat_desc} -> scipy two-tailed p = {recalc_p:.6f} violates p {op} {reported_p:.6f}",
            )
    return None


def grim_is_consistent(mean: float, n: int, decimal_places: int = 2) -> bool:
    """GRIM test: check whether mean is mathematically possible for integer-scale data of size N."""
    if n <= 0 or n >= 100:
        return True
    lower = mean - 0.5 * (10.0 ** (-decimal_places))
    upper = mean + 0.5 * (10.0 ** (-decimal_places))
    min_int = math.ceil(lower * n - 1e-9)
    max_int = math.floor(upper * n + 1e-9)
    return min_int <= max_int


def check_statistical_audit(paper: ParsedPaper) -> list[AuditFinding]:
    """Rule 4: Deterministic scipy.stats p-value recalculation (t, F, r, chi2, z) + GRIM checks."""
    findings: list[AuditFinding] = []

    text_units: list[tuple[str, str]] = [
        (f"{s.section} ({s.sentence_ref})", s.text) for s in paper.sentences
    ]
    for tbl in paper.tables:
        for r_idx, row in enumerate(tbl.rows):
            joined = " ".join(c.clean_text for c in row if c.clean_text)
            if joined:
                text_units.append((f"{tbl.table_id} [row {r_idx}]", joined))

    p_pat = r"[,;\s]+p\s*([=<>]=?)\s*([01]?\.\d+)"

    t_regex = re.compile(rf"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?){p_pat}", re.IGNORECASE)
    f_regex = re.compile(
        rf"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?){p_pat}"
    )
    r_regex = re.compile(rf"\br\s*\(\s*(\d+)\s*\)\s*=\s*([+-]?0?\.\d+){p_pat}")
    chi2_regex = re.compile(
        rf"(?:\\chi\^2|chi\^2|chi2|χ²)\s*\(\s*(?:df\s*=\s*)?(\d+(?:\.\d+)?)(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*(\d+(?:\.\d+)?){p_pat}",
        re.IGNORECASE,
    )
    z_regex = re.compile(rf"\b[zZ]\s*=\s*([+-]?\d+(?:\.\d+)?){p_pat}")
    grim_regex = re.compile(r"\bM\s*=\s*(\d+\.\d+)\b[^.;]{0,40}\b[Nn]\s*=\s*(\d{1,2})\b")

    for loc, raw_text in text_units:
        text = raw_text.replace("$", "")

        for m in t_regex.finditer(text):
            df, t_val, op, p_rep = float(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))
            if df <= 0:
                continue
            p_calc = float(2.0 * stats.t.sf(abs(t_val), df))
            fnd = _check_p_mismatch(f"t({df:g}) = {t_val:g}", loc, p_calc, op, p_rep)
            if fnd:
                findings.append(fnd)

        for m in f_regex.finditer(text):
            df1, df2, f_val, op, p_rep = (
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                m.group(4),
                float(m.group(5)),
            )
            if df1 <= 0 or df2 <= 0 or f_val < 0:
                continue
            p_calc = float(stats.f.sf(f_val, df1, df2))
            fnd = _check_p_mismatch(f"F({df1:g}, {df2:g}) = {f_val:g}", loc, p_calc, op, p_rep)
            if fnd:
                findings.append(fnd)

        for m in r_regex.finditer(text):
            df, r_val, op, p_rep = int(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))
            if df <= 0 or abs(r_val) >= 1.0:
                continue
            t_equiv = r_val * math.sqrt(df / (1.0 - r_val * r_val))
            p_calc = float(2.0 * stats.t.sf(abs(t_equiv), df))
            fnd = _check_p_mismatch(f"r({df}) = {r_val:g}", loc, p_calc, op, p_rep)
            if fnd:
                findings.append(fnd)

        for m in chi2_regex.finditer(text):
            df, c_val, op, p_rep = float(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))
            if df <= 0 or c_val < 0:
                continue
            p_calc = float(stats.chi2.sf(c_val, df))
            fnd = _check_p_mismatch(f"chi2({df:g}) = {c_val:g}", loc, p_calc, op, p_rep)
            if fnd:
                findings.append(fnd)

        for m in z_regex.finditer(text):
            z_val, op, p_rep = float(m.group(1)), m.group(2), float(m.group(3))
            p_calc = float(2.0 * stats.norm.sf(abs(z_val)))
            fnd = _check_p_mismatch(f"z = {z_val:g}", loc, p_calc, op, p_rep)
            if fnd:
                findings.append(fnd)

        for m in grim_regex.finditer(text):
            mean_str, n_val = m.group(1), int(m.group(2))
            mean_val = float(mean_str)
            dec = len(mean_str.split(".")[1])
            if 0 < n_val < 100 and not grim_is_consistent(mean_val, n_val, dec):
                nearest_int = round(mean_val * n_val)
                nearest_mean = nearest_int / n_val
                findings.append(
                    AuditFinding(
                        rule_id="STATISTICAL_AUDIT_GRIM",
                        severity=FindingSeverity.CRITICAL_DISCREPANCY,
                        title=f"GRIM failure: M = {mean_str} impossible for integer scale with N = {n_val}",
                        location=loc,
                        details=(
                            f"Mean {mean_str} cannot arise from {n_val} integer observations "
                            f"(nearest valid mean is {nearest_mean:.{dec}f})."
                        ),
                        math_receipt=(
                            f"M * N = {mean_val} * {n_val} = {mean_val * n_val:.4f}; "
                            f"nearest integer {nearest_int}/{n_val} = {nearest_mean:.4f}"
                        ),
                    )
                )

    return findings


def check_abstract_scope_drift(claim_batch: ProseClaimBatch) -> list[AuditFinding]:
    """Rule 5: Surface high-confidence Abstract vs Body/Appendix scope contradictions."""
    findings: list[AuditFinding] = []
    for item in claim_batch.abstract_body_alignment:
        if item.is_contradiction and item.confidence == "HIGH":
            table_note = f" ({item.target_table_id})" if item.target_table_id else ""
            findings.append(
                AuditFinding(
                    rule_id="ABSTRACT_SCOPE_DRIFT",
                    severity=FindingSeverity.SCOPE_AND_CITATION,
                    title=f"Abstract/Body scope drift{table_note}",
                    location=f"Abstract vs {item.body_section}{table_note}",
                    details=(
                        f"{item.explanation} "
                        f"Abstract: \"{item.abstract_quote}\" | "
                        f"{item.body_section}: \"{item.body_quote}\""
                    ),
                )
            )
    return findings


def run_all_checks(
    paper: ParsedPaper,
    table_batch: TableClassificationBatch,
    claim_batch: ProseClaimBatch,
) -> AuditResult:
    """Execute all 5 deterministic verification modules and return an AuditResult."""
    findings: list[AuditFinding] = []
    skipped: list[SkippedRule] = []

    f1, s1, claim_statuses = check_prose_table_mismatch(paper, claim_batch)
    findings.extend(f1)
    skipped.extend(s1)

    f2, s2 = check_typed_column_math(paper, table_batch)
    findings.extend(f2)
    skipped.extend(s2)

    findings.extend(check_structural_and_hygiene(paper, table_batch))
    findings.extend(check_statistical_audit(paper))
    findings.extend(check_abstract_scope_drift(claim_batch))

    return AuditResult(
        arxiv_id=paper.arxiv_id,
        findings=findings,
        skipped_rules=skipped,
        claim_statuses=claim_statuses,
        tables_parsed=len(paper.tables),
        claims_extracted=len(claim_batch.claims),
    )
