"""Streamlit Web GUI for Paper Auditor with session-only Gemini API key.

Launch with:
    streamlit run src/auditor/app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from auditor.checks import AuditResult, FindingSeverity, run_all_checks
from auditor.ingest import ParsedPaper, ParsedTable, ingest_paper, normalize_arxiv_id
from auditor.llm_client import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    AuditTelemetry,
    GeminiAuditClient,
)
from auditor.report import generate_markdown_report
from auditor.schemas import ProseClaimBatch, TableClassificationBatch, TableMetadata

BENCHMARK_PRESETS: list[tuple[str, str]] = [
    ("2611.15917v1", "ML Benchmark — Uncited Tables & Scope Drift"),
    ("2611.20762v1", "Theory Physics — Table 3 Transcription"),
    ("2307.14585v1", "Particle Physics — Quadrature Errors & Yield Typo"),
]

MODEL_OPTIONS: list[str] = [DEFAULT_PRIMARY_MODEL, DEFAULT_FALLBACK_MODEL]


def build_table_grid_rows(table: ParsedTable) -> list[dict[str, str]]:
    """Build display rows for st.dataframe from a ParsedTable."""
    headers = table.headers if table.headers else [f"col_{i}" for i in range(len(table.rows[0]) if table.rows else 0)]
    # Deduplicate header names so dict keys never collide
    unique_headers: list[str] = []
    seen: dict[str, int] = {}
    for h in headers:
        base = h or "col"
        count = seen.get(base, 0)
        seen[base] = count + 1
        unique_headers.append(base if count == 0 else f"{base} ({count + 1})")

    grid: list[dict[str, str]] = []
    for row in table.rows:
        record: dict[str, str] = {}
        for c_idx, col_name in enumerate(unique_headers):
            if c_idx < len(row):
                cell = row[c_idx]
                record[col_name] = cell.clean_text if not cell.is_empty else "—"
            else:
                record[col_name] = "—"
        grid.append(record)
    return grid


def build_column_tag_rows(meta: TableMetadata | None) -> list[dict[str, Any]]:
    """Build display rows for Gemini's column semantic tags."""
    if meta is None:
        return []
    return [
        {
            "Col": tag.col_index,
            "Header": tag.header_name,
            "Semantic Type": tag.semantic_type.value,
            "Unit / Scale": tag.unit_or_scale or "—",
            "Reasoning": tag.reasoning,
        }
        for tag in meta.columns
    ]


def build_claims_rows(claim_batch: ProseClaimBatch, audit_result: AuditResult) -> list[dict[str, Any]]:
    """Build filterable dataframe rows for Tab 3 (Extracted Prose Claims)."""
    rows: list[dict[str, Any]] = []
    for c in claim_batch.claims:
        val_display = f"{c.claimed_value:g}"
        if c.power_of_10 != 0:
            val_display += f"e{c.power_of_10:+d}"
        if c.claimed_uncertainty is not None:
            val_display += f" ± {c.claimed_uncertainty:g}"
        rows.append(
            {
                "claim_id": c.claim_id,
                "source_section": c.source_section,
                "sentence_ref": c.sentence_ref,
                "entity_or_model": c.entity_or_model,
                "metric_name": c.metric_name,
                "claimed_value": val_display,
                "target_table_id": c.target_table_id or "—",
                "match_status": audit_result.claim_statuses.get(c.claim_id, "UNLINKED"),
                "exact_quote": c.exact_quote,
            }
        )
    return rows


def _execute_audit_pipeline(
    st: Any,
    raw_arxiv_input: str,
    api_key: str,
    selected_model: str,
    use_cache: bool,
) -> dict[str, Any]:
    """Run the 4-step pipeline inside st.status and return the session payload."""
    arxiv_id = normalize_arxiv_id(raw_arxiv_input)
    if not arxiv_id:
        raise ValueError("Please enter a valid arXiv ID or arXiv URL.")

    with st.status(f"Auditing manuscript `{arxiv_id}`...", expanded=True) as status:
        # Step 1: Fetch & flatten LaTeX source
        st.write("1. Fetching & flattening LaTeX source from arXiv...")
        paper: ParsedPaper = ingest_paper(
            arxiv_id=arxiv_id,
            cache_dir=Path(".cache/arxiv"),
            use_cache=use_cache,
        )
        st.write(
            f"   ↳ Merged **{paper.merged_tex_files}** `.tex` file(s), "
            f"extracted **{len(paper.tables)}** numbered table(s), and "
            f"**{len(paper.sentences)}** numbered sentence(s)."
        )

        # Initialize Gemini client strictly from session-only api_key
        llm_client = GeminiAuditClient(
            api_key=api_key,
            primary_model=selected_model,
            fallback_model=DEFAULT_FALLBACK_MODEL,
        )

        # Step 2: Pass 1 — Semantic table column tagging
        st.write(f"2. Pass 1: Semantic table column tagging (Gemini `{selected_model}`, LOW thinking)...")
        table_batch: TableClassificationBatch = llm_client.classify_tables(paper)

        # Step 3: Pass 2 — Prose claim extraction & scope alignment
        st.write(f"3. Pass 2: Prose claim extraction & scope alignment (Gemini `{llm_client.telemetry.model_used}`, MEDIUM thinking)...")
        claim_batch: ProseClaimBatch = llm_client.extract_prose_claims(paper)

        # Step 4: Pass 3 — Deterministic Python math & statistical checks
        st.write("4. Pass 3: Running deterministic Python math & statistical checks...")
        audit_result: AuditResult = run_all_checks(
            paper=paper,
            table_batch=table_batch,
            claim_batch=claim_batch,
        )
        markdown_report = generate_markdown_report(
            paper=paper,
            audit_result=audit_result,
            telemetry=llm_client.telemetry,
        )

        status.update(
            label=f"Audit complete for `{arxiv_id}` — {len(audit_result.findings)} finding(s) flagged.",
            state="complete",
            expanded=False,
        )

    return {
        "arxiv_id": arxiv_id,
        "paper": paper,
        "table_batch": table_batch,
        "claim_batch": claim_batch,
        "audit_result": audit_result,
        "telemetry": llm_client.telemetry,
        "markdown_report": markdown_report,
    }


def main() -> None:
    """Render the Streamlit Paper Auditor application."""
    import streamlit as st

    st.set_page_config(
        page_title="Paper Auditor — Hybrid Research Data Verification",
        page_icon="🔬",
        layout="wide",
    )

    if "arxiv_id_input" not in st.session_state:
        st.session_state["arxiv_id_input"] = ""
    if "pending_preset_run" not in st.session_state:
        st.session_state["pending_preset_run"] = False

    # --- A. Sidebar ---
    with st.sidebar:
        st.header("Configuration")

        st.text_input(
            "Gemini API Key (session-only)",
            type="password",
            key="gemini_api_key",
            placeholder="AIzaSy...",
            help="Stored in memory for this browser session only and cleared when you close the tab.",
        )

        selected_model = st.selectbox(
            "Primary Gemini Model",
            options=MODEL_OPTIONS,
            index=0,
            key="selected_model",
            help="Automatically falls back to gemini-3.8-flash on 429 / quota limits.",
        )

        use_cache = st.checkbox(
            "Use cached arXiv source if available",
            value=True,
            key="use_cache",
        )

        st.divider()
        st.subheader("Benchmark Presets")
        st.caption("One-click audits on real arXiv v1 manuscripts with known errors:")

        for preset_id, preset_desc in BENCHMARK_PRESETS:
            if st.button(
                f"{preset_id}\n{preset_desc}",
                key=f"preset_{preset_id}",
                use_container_width=True,
            ):
                st.session_state["arxiv_id_input"] = preset_id
                st.session_state["pending_preset_run"] = True

    # --- B. Main Input Bar & Guardrails ---
    st.title("Research Paper Data Auditor")
    st.caption(
        "Hybrid Deterministic + LLM Verification — Gemini tags semantics & extracts claims; "
        "Python executes 100% of parsing, sums, quadrature errors, and statistical recalculations."
    )

    api_key = st.session_state.get("gemini_api_key", "").strip()
    has_api_key = bool(api_key)

    col_input, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_input:
        raw_arxiv = st.text_input(
            "arXiv ID or URL",
            key="arxiv_id_input",
            placeholder="e.g., 2307.14585v1 or https://arxiv.org/abs/2307.14585v1",
        )
    with col_btn:
        run_clicked = st.button(
            "Run Audit",
            type="primary",
            disabled=not has_api_key,
            use_container_width=True,
        )

    cleaned_preview = normalize_arxiv_id(raw_arxiv)
    if raw_arxiv.strip() and cleaned_preview != raw_arxiv.strip():
        st.caption(f"Normalized arXiv ID: `{cleaned_preview}`")

    if not has_api_key:
        st.warning("Enter your Gemini API key in the sidebar to start.")

    should_run = False
    if st.session_state.get("pending_preset_run"):
        st.session_state["pending_preset_run"] = False
        if has_api_key:
            should_run = True
        else:
            st.warning("Enter your Gemini API key in the sidebar to start.")
    elif run_clicked:
        should_run = True

    # --- C. Live Execution Status ---
    if should_run:
        if not cleaned_preview:
            st.error("Please enter an arXiv ID or URL before running an audit.")
        else:
            try:
                payload = _execute_audit_pipeline(
                    st=st,
                    raw_arxiv_input=cleaned_preview,
                    api_key=api_key,
                    selected_model=selected_model,
                    use_cache=use_cache,
                )
                st.session_state["audit_result"] = payload
            except Exception as exc:
                st.error(f"Audit failed: {exc}")

    # --- D. Telemetry Strip & E. Tabbed Workspace ---
    result_bundle = st.session_state.get("audit_result")
    if not result_bundle:
        st.info("Enter an arXiv ID above or choose a benchmark preset in the sidebar to begin.")
        return

    paper: ParsedPaper = result_bundle["paper"]
    table_batch: TableClassificationBatch = result_bundle["table_batch"]
    claim_batch: ProseClaimBatch = result_bundle["claim_batch"]
    audit_result: AuditResult = result_bundle["audit_result"]
    telemetry: AuditTelemetry = result_bundle["telemetry"]
    markdown_report: str = result_bundle["markdown_report"]
    arxiv_id: str = result_bundle["arxiv_id"]

    critical_findings = [
        f for f in audit_result.findings if f.severity == FindingSeverity.CRITICAL_DISCREPANCY
    ]
    scope_findings = [
        f for f in audit_result.findings if f.severity == FindingSeverity.SCOPE_AND_CITATION
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Critical Discrepancies", len(critical_findings))
    m2.metric("Scope & Citation Alerts", len(scope_findings))
    m3.metric("Tables Audited", audit_result.tables_parsed)
    api_usage_label = f"{telemetry.api_calls_made} Calls | {telemetry.model_used}"
    fallback_delta = "Fallback: gemini-3.8-flash" if telemetry.fallback_triggered else None
    m4.metric("API Usage", api_usage_label, delta=fallback_delta)

    tab_findings, tab_tables, tab_claims, tab_report = st.tabs(
        [
            "Audit Findings",
            "Parsed Tables & Semantic Tags",
            "Extracted Prose Claims",
            "Markdown Report & Export",
        ]
    )

    # --- Tab 1: Audit Findings ---
    with tab_findings:
        severity_filter = st.radio(
            "Filter by Severity",
            options=["All", "Critical Discrepancies", "Scope & Citation"],
            horizontal=True,
            key="severity_filter",
        )

        if severity_filter == "Critical Discrepancies":
            visible_findings = critical_findings
        elif severity_filter == "Scope & Citation":
            visible_findings = scope_findings
        else:
            visible_findings = audit_result.findings

        if not visible_findings:
            st.success("No findings match the current severity filter.")
        else:
            for idx, finding in enumerate(visible_findings):
                is_crit = finding.severity == FindingSeverity.CRITICAL_DISCREPANCY
                badge = "🔴 CRITICAL_DISCREPANCY" if is_crit else "🟡 SCOPE_AND_CITATION"
                with st.container(border=True):
                    top_left, top_right = st.columns([5, 1])
                    with top_left:
                        st.markdown(f"**{badge}** · `{finding.rule_id}` — **{finding.title}**")
                    with top_right:
                        st.checkbox(
                            "Reviewed",
                            key=f"review_{arxiv_id}_{finding.rule_id}_{idx}",
                        )
                    st.caption(f"Location: `{finding.location}`")
                    st.write(finding.details)
                    if finding.math_receipt:
                        st.markdown("**Math Receipt (Python Deterministic Verification)**")
                        st.code(finding.math_receipt, language="text")

    # --- Tab 2: Parsed Tables & Semantic Tags ---
    with tab_tables:
        if not paper.tables:
            st.info("No captioned numbered tables were parsed from this manuscript.")
        else:
            table_options = [f"{t.table_id} ({t.roman_id})" for t in paper.tables]
            selected_idx = st.selectbox(
                "Select Parsed Table",
                options=list(range(len(paper.tables))),
                format_func=lambda i: table_options[i],
                key="selected_table_idx",
            )
            chosen_table = paper.tables[selected_idx]

            meta_map = {tm.table_id.lower(): tm for tm in table_batch.tables}
            chosen_meta = (
                meta_map.get(chosen_table.table_id.lower())
                or meta_map.get(chosen_table.roman_id.lower())
            )

            st.markdown(f"**Caption:** {chosen_table.caption}")
            label_str = f"`\\label{{{chosen_table.label}}}`" if chosen_table.label else "`none`"
            appendix_str = "Appendix" if chosen_table.in_appendix else "Main Body"
            total_str = (
                f"Yes (row {chosen_meta.total_row_index})"
                if (chosen_meta and chosen_meta.has_total_row)
                else "No"
            )
            st.caption(f"Label: {label_str} · Placement: {appendix_str} · Total Row: {total_str}")

            st.subheader("Gemini Column Semantic Tags")
            tag_rows = build_column_tag_rows(chosen_meta)
            if tag_rows:
                st.dataframe(tag_rows, use_container_width=True, hide_index=True)
            else:
                st.info("No semantic column tags were returned for this table.")

            st.subheader("Parsed Table Grid")
            grid_rows = build_table_grid_rows(chosen_table)
            st.dataframe(grid_rows, use_container_width=True, hide_index=True)

    # --- Tab 3: Extracted Prose Claims ---
    with tab_claims:
        claim_rows = build_claims_rows(claim_batch, audit_result)
        if not claim_rows:
            st.info("No quantitative prose claims were extracted from this manuscript.")
        else:
            f_col1, f_col2 = st.columns(2)
            all_sections = sorted({r["source_section"] for r in claim_rows})
            all_statuses = sorted({r["match_status"] for r in claim_rows})
            with f_col1:
                selected_sections = st.multiselect(
                    "Filter by Section",
                    options=all_sections,
                    default=all_sections,
                    key="claims_section_filter",
                )
            with f_col2:
                selected_statuses = st.multiselect(
                    "Filter by Match Status",
                    options=all_statuses,
                    default=all_statuses,
                    key="claims_status_filter",
                )

            filtered_claims = [
                r
                for r in claim_rows
                if r["source_section"] in selected_sections and r["match_status"] in selected_statuses
            ]
            st.dataframe(filtered_claims, use_container_width=True, hide_index=True)

    # --- Tab 4: Markdown Report & Export ---
    with tab_report:
        safe_fname = arxiv_id.replace("/", "_")
        st.download_button(
            label=f"Download audit_{safe_fname}.md",
            data=markdown_report,
            file_name=f"audit_{safe_fname}.md",
            mime="text/markdown",
            type="primary",
        )
        st.divider()
        st.markdown(markdown_report)


if __name__ == "__main__":
    main()
