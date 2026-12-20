"""Built-in regression benchmark suite and unit tests for paper-auditor.

Compatible with both `pytest` and `python3 -m unittest`.
Set `RUN_LIVE_ARXIV_TESTS=1` (with network access) to also run live arXiv downloads.
"""

from __future__ import annotations

import gzip
import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from auditor.checks import (
    FindingSeverity,
    check_statistical_audit,
    grim_is_consistent,
    run_all_checks,
)
from auditor.ingest import (
    download_arxiv_source,
    find_root_tex,
    flatten_latex,
    ingest_latex_source,
    parse_numeric_cell,
    strip_latex_comments,
)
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


def _build_2611_15917v1_latex() -> str:
    """Fixture modeling 2611.15917v1 (ML Benchmark) with uncited Appendix tables,
    multi-model accuracy tables (Tables 11 & 12), and Abstract vs Appendix Table 12 drift.
    """
    uncited_indices = {5, 8, 12, 13, 15, 16, 17}
    cited_refs = [f"Table~\\ref{{tab:t{i}}}" for i in range(1, 18) if i not in uncited_indices]

    tables_tex: list[str] = []
    for i in range(1, 18):
        if i == 4:
            tables_tex.append(r"\appendix")
        if i in (11, 12):
            caption = (
                "Multi-model benchmark accuracy across evaluation splits."
                if i == 11
                else "Oracle-tuned baseline parity comparison on held-out tasks."
            )
            tables_tex.append(
                f"""
\\begin{{table}}[t]
\\centering
\\caption{{{caption}}}
\\label{{tab:t{i}}}
\\begin{{tabular}}{{lcc}}
\\toprule
Model & Accuracy (\\%) & F1 (\\%) \\\\
\\midrule
Baseline-Zero & 72.4 & 70.1 \\\\
Trained-Base & 84.6 & 83.2 \\\\
Oracle-Tuned & 85.1 & 83.9 \\\\
Ditto & 85.0 & 83.7 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
            )
        else:
            tables_tex.append(
                f"""
\\begin{{table}}[t]
\\centering
\\caption{{Benchmark summary table {i}.}}
\\label{{tab:t{i}}}
\\begin{{tabular}}{{lc}}
\\toprule
Method & Score \\\\
\\midrule
Method-A & 78.2 \\\\
Method-B & 81.5 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
            )

    return (
        r"""
\documentclass{article}
\begin{document}
\begin{abstract}
We introduce Ditto and show that it matches Trained-Base across all benchmarks without task-specific tuning.
\end{abstract}

\section{Experiments}
We report main results in """
        + ", ".join(cited_refs)
        + r""".
Ditto achieves 85.0\% accuracy in Table~\ref{tab:t11}.

\section{Discussion}
In the Appendix, parity with the oracle-tuned baseline requires per-task validation threshold selection rather than zero-shot transfer.
"""
        + "\n".join(tables_tex)
        + r"\end{document}"
    )


def _build_2611_20762v1_latex() -> str:
    """Fixture modeling 2611.20762v1 (Theoretical Physics) with equation alignment arrays
    (must NOT become phantom tables) and a_tau transcription mismatch vs Table 3.
    """
    return r"""
\documentclass{article}
\begin{document}
\begin{abstract}
We compute the anomalous magnetic moment of the tau lepton, obtaining $a_{\tau} = 1.17721 \times 10^{-3}$ in our full calculation.
\end{abstract}

\section{Formulation}
The effective Lagrangian obeys standard alignment equations:
\begin{align}
\mathcal{L}_{\text{eff}} &= \bar{\tau} \left( i \not\!\partial - m_\tau \right) \tau + \frac{e}{4 m_\tau} a_\tau \bar{\tau} \sigma^{\mu\nu} \tau F_{\mu\nu}, \\
a_\tau^{\text{QED}} &= \frac{\alpha}{2\pi} + c_2 \left(\frac{\alpha}{\pi}\right)^2.
\end{align}

An uncaptioned layout array inside display math must never be parsed as a table:
\[
\begin{tabular}{cc}
1 & 2 \\
3 & 4 \\
\end{tabular}
\]

\section{Results}
We summarize input parameters in Table~\ref{tab:inputs}, loop contributions in Table~\ref{tab:loops}, and final observables in Table~\ref{tab:final}.
Our final prediction for the tau anomalous magnetic moment is $a_{\tau} = 1.17721 \times 10^{-3}$, as reported in Table~\ref{tab:final}.

\begin{table}[h]
\caption{Input electroweak parameters.}
\label{tab:inputs}
\begin{tabular}{lc}
\toprule
Parameter & Value \\
\midrule
$m_\tau$ (GeV) & 1.77686 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\caption{Individual loop contributions to $a_\tau$ ($10^{-3}$).}
\label{tab:loops}
\begin{tabular}{lc}
\toprule
Contribution & Value \\
\midrule
1-loop QED & 1.16141 \\
Hadronic VP & 0.00338 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\caption{Final summary of lepton anomalous magnetic moments.}
\label{tab:final}
\begin{tabular}{lc}
\toprule
Observable & Prediction ($\times 10^{-3}$) \\
\midrule
$a_{\tau}$ & 1.17271 \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"""


def _build_2307_14585v1_latex() -> str:
    """Fixture modeling 2307.14585v1 (Experimental Particle Physics) with event yield
    transcription typo in Table II (13717 vs body value 137317).
    """
    return r"""
\documentclass{revtex4-2}
\begin{document}
\begin{abstract}
We measure the signal event yield in the primary decay channel and observe 137,317 signal events.
\end{abstract}

\section{Event Selection}
Selection efficiencies are listed in Table~I, and the fitted event yields are summarized in Table~II.
From the unbinned maximum-likelihood fit, the signal yield is $137,317 \pm 420$ events, as shown in Table~II.

\begin{table}[h]
\caption{Selection efficiencies across trigger categories.}
\label{tab:eff}
\begin{tabular}{lc}
\hline
Category & Efficiency (\%) \\
\hline
Trigger A & 94.2 \\
Trigger B & 88.5 \\
\hline
\end{tabular}
\end{table}

\begin{table}[h]
\caption{Fitted event yields for signal and background components.}
\label{tab:yields}
\begin{tabular}{lc}
\hline
Component & Event Yield \\
\hline
Signal yield & $13717 \pm 420$ \\
Combinatorial background & $4210 \pm 110$ \\
\hline
\end{tabular}
\end{table}
\end{document}
"""


class TestBenchmarkPapers(unittest.TestCase):
    """Regression suite covering the three real arXiv v1 benchmark papers."""

    def test_2611_15917v1_ml_benchmark(self) -> None:
        paper = ingest_latex_source(_build_2611_15917v1_latex(), arxiv_id="2611.15917v1")
        self.assertEqual(len(paper.tables), 17)

        # Build semantic classifications: Tables 11 & 12 accuracy/F1 columns are independent_metric
        table_meta: list[TableMetadata] = []
        for t in paper.tables:
            cols = [
                ColumnTag(
                    col_index=0,
                    header_name=t.headers[0],
                    semantic_type=ColumnSemanticType.identifier_or_text,
                    reasoning="Model/method identifier.",
                )
            ]
            for c_idx in range(1, len(t.headers)):
                cols.append(
                    ColumnTag(
                        col_index=c_idx,
                        header_name=t.headers[c_idx],
                        semantic_type=ColumnSemanticType.independent_metric,
                        unit_or_scale="%",
                        reasoning="Standalone accuracy/F1 score across independent models.",
                    )
                )
            table_meta.append(
                TableMetadata(
                    table_id=t.table_id,
                    has_total_row=False,
                    total_row_index=None,
                    columns=cols,
                )
            )

        table_batch = TableClassificationBatch(tables=table_meta)
        claim_batch = ProseClaimBatch(
            claims=[
                QuantitativeClaim(
                    claim_id="C1",
                    source_section="Experiments",
                    sentence_ref="S3",
                    exact_quote="Ditto achieves 85.0% accuracy in Table 11.",
                    entity_or_model="Ditto",
                    metric_name="Accuracy",
                    claimed_value=85.0,
                    target_table_id="Table 11",
                    is_comparative_claim=False,
                )
            ],
            abstract_body_alignment=[
                ScopeAlignmentCheck(
                    check_id="A1",
                    abstract_quote="Ditto matches Trained-Base across all benchmarks without task-specific tuning.",
                    body_section="Discussion",
                    body_quote="Parity with the oracle-tuned baseline requires per-task validation threshold selection.",
                    target_table_id="Table 12",
                    is_contradiction=True,
                    confidence="HIGH",
                    explanation="Abstract claims tuning-free parity, whereas Appendix Table 12 relies on oracle-tuned validation selection.",
                )
            ],
        )

        result = run_all_checks(paper, table_batch, claim_batch)

        # Must catch uncited Appendix tables: 5, 8, 12, 13, 15, 16, 17
        uncited_tables = {
            f.location.split(" ")[0] + " " + f.location.split(" ")[1]
            for f in result.findings
            if f.rule_id == "TABLE_UNCITED"
        }
        expected_uncited = {f"Table {n}" for n in (5, 8, 12, 13, 15, 16, 17)}
        self.assertEqual(uncited_tables, expected_uncited)

        # Must catch Abstract/Summary scope drift vs Appendix Table 12
        drift_findings = [f for f in result.findings if f.rule_id == "ABSTRACT_SCOPE_DRIFT"]
        self.assertEqual(len(drift_findings), 1)
        self.assertIn("Table 12", drift_findings[0].location)

        # Must NOT flag 100% sum errors on multi-model accuracy columns in Tables 11 and 12
        math_findings = [f for f in result.findings if f.rule_id == "TYPED_COLUMN_MATH"]
        self.assertEqual(math_findings, [])
        skipped_targets = [s.target for s in result.skipped_rules if s.rule_id == "TYPED_COLUMN_MATH"]
        self.assertTrue(any("Table 11" in t for t in skipped_targets))
        self.assertTrue(any("Table 12" in t for t in skipped_targets))

    def test_2611_20762v1_theoretical_physics(self) -> None:
        paper = ingest_latex_source(_build_2611_20762v1_latex(), arxiv_id="2611.20762v1")

        # Must NOT invent phantom tables from align or uncaptioned tabular blocks
        self.assertEqual(len(paper.tables), 3)
        self.assertEqual([t.table_id for t in paper.tables], ["Table 1", "Table 2", "Table 3"])

        table_batch = TableClassificationBatch(
            tables=[
                TableMetadata(
                    table_id="Table 3",
                    has_total_row=False,
                    columns=[
                        ColumnTag(
                            col_index=0,
                            header_name="Observable",
                            semantic_type=ColumnSemanticType.identifier_or_text,
                            reasoning="Physics observable name.",
                        ),
                        ColumnTag(
                            col_index=1,
                            header_name="Prediction (x 10^-3)",
                            semantic_type=ColumnSemanticType.independent_metric,
                            unit_or_scale="10^-3",
                            reasoning="Physical constant prediction.",
                        ),
                    ],
                )
            ]
        )
        claim_batch = ProseClaimBatch(
            claims=[
                QuantitativeClaim(
                    claim_id="C1",
                    source_section="Results",
                    sentence_ref="S4",
                    exact_quote="a_tau = 1.17721 x 10^-3",
                    entity_or_model="a_tau",
                    metric_name="Prediction",
                    claimed_value=1.17721,
                    power_of_10=-3,
                    target_table_id="Table 3",
                )
            ],
            abstract_body_alignment=[],
        )

        result = run_all_checks(paper, table_batch, claim_batch)
        mismatches = [f for f in result.findings if f.rule_id == "PROSE_TABLE_MISMATCH"]
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0].severity, FindingSeverity.CRITICAL_DISCREPANCY)
        self.assertIn("Table 3", mismatches[0].location)
        self.assertIsNotNone(mismatches[0].math_receipt)

    def test_2307_14585v1_particle_physics(self) -> None:
        paper = ingest_latex_source(_build_2307_14585v1_latex(), arxiv_id="2307.14585v1")
        self.assertEqual(len(paper.tables), 2)
        self.assertEqual(paper.tables[1].roman_id, "Table II")

        table_batch = TableClassificationBatch(
            tables=[
                TableMetadata(
                    table_id="Table II",
                    has_total_row=False,
                    columns=[
                        ColumnTag(
                            col_index=0,
                            header_name="Component",
                            semantic_type=ColumnSemanticType.identifier_or_text,
                            reasoning="Component name.",
                        ),
                        ColumnTag(
                            col_index=1,
                            header_name="Event Yield",
                            semantic_type=ColumnSemanticType.linear_sum,
                            unit_or_scale="events",
                            reasoning="Additive event yield counts.",
                        ),
                    ],
                )
            ]
        )
        claim_batch = ProseClaimBatch(
            claims=[
                QuantitativeClaim(
                    claim_id="C1",
                    source_section="Event Selection",
                    sentence_ref="S3",
                    exact_quote="the signal yield is 137,317 +/- 420 events, as shown in Table II",
                    entity_or_model="Signal yield",
                    metric_name="Event Yield",
                    claimed_value=137317.0,
                    claimed_uncertainty=420.0,
                    target_table_id="Table II",
                )
            ],
            abstract_body_alignment=[],
        )

        result = run_all_checks(paper, table_batch, claim_batch)
        mismatches = [f for f in result.findings if f.rule_id == "PROSE_TABLE_MISMATCH"]
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0].severity, FindingSeverity.CRITICAL_DISCREPANCY)
        self.assertIn("137317", mismatches[0].math_receipt or "")
        self.assertIn("13717", mismatches[0].math_receipt or "")


class TestDeterministicEngineAndIngest(unittest.TestCase):
    """Unit tests for typed column math, stats/GRIM, hygiene, LaTeX flattening, and LLM fallback."""

    def test_quadrature_linear_and_partition_checks(self) -> None:
        tex = r"""
\documentclass{article}
\begin{document}
\section{Results}
See Table~\ref{tab:budget}.
\begin{table}[h]
\caption{Error budget and share breakdown.}
\label{tab:budget}
\begin{tabular}{lccc}
\toprule
Source & Share (\%) & Count & Syst. Error \\
\midrule
A & 40.0 & 10 & 3.0 \\
B & 55.0 & 15 & 4.0 \\
Total & 95.0 & 30 & 6.0 \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"""
        paper = ingest_latex_source(tex, arxiv_id="unit-math")
        table_batch = TableClassificationBatch(
            tables=[
                TableMetadata(
                    table_id="Table 1",
                    has_total_row=True,
                    total_row_index=2,
                    columns=[
                        ColumnTag(col_index=0, header_name="Source", semantic_type=ColumnSemanticType.identifier_or_text, reasoning="Label"),
                        ColumnTag(col_index=1, header_name="Share (%)", semantic_type=ColumnSemanticType.partition_pct, reasoning="Shares of 100%"),
                        ColumnTag(col_index=2, header_name="Count", semantic_type=ColumnSemanticType.linear_sum, reasoning="Additive counts"),
                        ColumnTag(col_index=3, header_name="Syst. Error", semantic_type=ColumnSemanticType.quadrature_error, reasoning="Independent uncertainties"),
                    ],
                )
            ]
        )
        result = run_all_checks(paper, table_batch, ProseClaimBatch(claims=[], abstract_body_alignment=[]))
        math_titles = [f.title for f in result.findings if f.rule_id == "TYPED_COLUMN_MATH"]
        self.assertEqual(len(math_titles), 3)
        self.assertTrue(any("100%" in t for t in math_titles))
        self.assertTrue(any("linear sum" in t for t in math_titles))
        self.assertTrue(any("quadrature error" in t for t in math_titles))

    def test_statistical_audit_and_grim(self) -> None:
        tex = r"""
\documentclass{article}
\begin{document}
\section{Results}
Group differences were reported as t(28) = 1.50, p = 0.020, and F(2, 45) = 4.10, p = 0.023.
Survey responses had M = 3.45 (N = 15) on a 5-point integer scale.
Also TODO: verify [CITE] illustrative numbers.
\end{document}
"""
        paper = ingest_latex_source(tex, arxiv_id="unit-stats")
        stat_findings = check_statistical_audit(paper)
        # t(28) = 1.50 has true p ≈ 0.1448 (significance flip vs reported 0.020)
        # F(2, 45) = 4.10 has true p ≈ 0.0231 (matches 0.023 -> must NOT flag)
        # M = 3.45, N = 15 fails GRIM (51.75 not an integer)
        rules = [f.rule_id for f in stat_findings]
        self.assertIn("STATISTICAL_AUDIT", rules)
        self.assertIn("STATISTICAL_AUDIT_GRIM", rules)
        self.assertEqual(len(stat_findings), 2)
        self.assertTrue(grim_is_consistent(3.40, 15, 2))
        self.assertFalse(grim_is_consistent(3.45, 15, 2))

        full = run_all_checks(paper, TableClassificationBatch(tables=[]), ProseClaimBatch(claims=[], abstract_body_alignment=[]))
        placeholder_hits = [f for f in full.findings if f.rule_id == "PLACEHOLDER_ARTIFACT"]
        self.assertGreaterEqual(len(placeholder_hits), 3)

    def test_comment_stripping_flattening_and_cell_parsing(self) -> None:
        self.assertEqual(strip_latex_comments(r"Gain is 50\% % inline comment"), r"Gain is 50\% ")
        cell = parse_numeric_cell(r"\textbf{$137,317 \pm 420$}")
        self.assertEqual(cell.numeric_value, 137317.0)
        self.assertEqual(cell.uncertainty, 420.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "main.tex"
            sub = Path(tmp) / "sec_results.tex"
            sub.write_text(r"\section{Results} Value is 42.", encoding="utf-8")
            root.write_text(
                "\\documentclass{article}\n\\begin{document}\n\\input{sec_results}\n\\end{document}\n",
                encoding="utf-8",
            )
            self.assertEqual(find_root_tex(Path(tmp)), root)
            flat = flatten_latex(root)
            self.assertIn("Value is 42.", flat)

    def test_download_handles_tar_gz_and_single_gzipped_tex(self) -> None:
        sample_tex = b"\\documentclass{article}\\begin{document}Hello\\end{document}"

        # Case 1: single gzipped .tex
        gz_bytes = gzip.compress(sample_tex)

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            with patch("urllib.request.urlopen", return_value=_FakeResp(gz_bytes)):
                src_dir = download_arxiv_source("9999.00001v1", cache_dir=Path(tmp))
                self.assertTrue((src_dir / "main.tex").exists())

            # Case 2: .tar.gz bundle
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                info = tarfile.TarInfo(name="paper.tex")
                info.size = len(sample_tex)
                tf.addfile(info, io.BytesIO(sample_tex))
            with patch("urllib.request.urlopen", return_value=_FakeResp(tar_buf.getvalue())):
                src_dir2 = download_arxiv_source("9999.00002v1", cache_dir=Path(tmp))
                self.assertTrue((src_dir2 / "paper.tex").exists())

    def test_llm_client_fallback_and_report_generation(self) -> None:
        calls: list[str] = []

        class _FakeModels:
            def generate_content(self, model: str, contents: str, config: object) -> object:
                calls.append(model)
                if model == "gemini-4-hydrogen":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
                if "Classify all" in contents:
                    payload = TableClassificationBatch(tables=[]).model_dump_json()
                else:
                    payload = ProseClaimBatch(claims=[], abstract_body_alignment=[]).model_dump_json()
                return SimpleNamespace(
                    text=payload,
                    parsed=None,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=120,
                        candidates_token_count=45,
                        total_token_count=165,
                    ),
                )

        fake_genai_client = SimpleNamespace(models=_FakeModels())
        client = GeminiAuditClient(
            client=fake_genai_client,
            base_backoff_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        paper = ingest_latex_source(_build_2307_14585v1_latex(), arxiv_id="2307.14585v1")
        t_batch = client.classify_tables(paper)
        c_batch = client.extract_prose_claims(paper)

        self.assertTrue(client.telemetry.fallback_triggered)
        self.assertEqual(client.telemetry.model_used, "gemini-3.8-flash")
        self.assertEqual(client.telemetry.api_calls_made, 2)
        self.assertEqual(client.telemetry.tokens_used, 330)
        self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.8-flash"])

        result = run_all_checks(paper, t_batch, c_batch)
        md = generate_markdown_report(paper, result, client.telemetry)
        self.assertIn("## [CRITICAL_DISCREPANCY]", md)
        self.assertIn("## [SCOPE_AND_CITATION]", md)
        self.assertIn("## Audit Telemetry", md)
        self.assertIn("`gemini-3.8-flash`", md)
        self.assertIn("2/2", md)


@unittest.skipUnless(
    os.getenv("RUN_LIVE_ARXIV_TESTS") == "1",
    "Set RUN_LIVE_ARXIV_TESTS=1 to execute live arXiv source downloads.",
)
class TestLiveArxivIngest(unittest.TestCase):
    """Optional live integration test against arXiv e-print endpoints."""

    def test_live_download_2307_14585v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = download_arxiv_source("2307.14585v1", cache_dir=Path(tmp))
            root = find_root_tex(src_dir)
            flattened = flatten_latex(root)
            paper = ingest_latex_source(flattened, arxiv_id="2307.14585v1")
            self.assertGreaterEqual(len(paper.tables), 2)


if __name__ == "__main__":
    unittest.main()


class TestStreamlitAppAndHelpers(unittest.TestCase):
    """Unit tests for Streamlit app helpers, URL normalization, cache bypass, and explicit api_key."""

    def test_normalize_arxiv_id(self) -> None:
        from auditor.ingest import normalize_arxiv_id

        self.assertEqual(normalize_arxiv_id("https://arxiv.org/abs/2611.15917v1"), "2611.15917v1")
        self.assertEqual(normalize_arxiv_id("https://arxiv.org/pdf/2307.14585v1.pdf"), "2307.14585v1")
        self.assertEqual(normalize_arxiv_id("http://arxiv.org/e-print/2611.20762v1?foo=bar"), "2611.20762v1")
        self.assertEqual(normalize_arxiv_id("arXiv:2307.14585v1"), "2307.14585v1")
        self.assertEqual(normalize_arxiv_id("  2611.15917v1  "), "2611.15917v1")

    def test_app_helpers_and_claim_statuses(self) -> None:
        from auditor.app import (
            BENCHMARK_PRESETS,
            build_claims_rows,
            build_column_tag_rows,
            build_table_grid_rows,
        )

        self.assertEqual(len(BENCHMARK_PRESETS), 3)
        paper = ingest_latex_source(_build_2307_14585v1_latex(), arxiv_id="2307.14585v1")
        table_meta = TableMetadata(
            table_id="Table II",
            has_total_row=False,
            columns=[
                ColumnTag(col_index=0, header_name="Component", semantic_type=ColumnSemanticType.identifier_or_text, reasoning="Label"),
                ColumnTag(col_index=1, header_name="Event Yield", semantic_type=ColumnSemanticType.linear_sum, reasoning="Counts"),
            ],
        )
        claim_batch = ProseClaimBatch(
            claims=[
                QuantitativeClaim(
                    claim_id="C1",
                    source_section="Event Selection",
                    sentence_ref="S3",
                    exact_quote="137,317 +/- 420",
                    entity_or_model="Signal yield",
                    metric_name="Event Yield",
                    claimed_value=137317.0,
                    target_table_id="Table II",
                )
            ],
            abstract_body_alignment=[],
        )
        res = run_all_checks(paper, TableClassificationBatch(tables=[table_meta]), claim_batch)
        self.assertEqual(res.claim_statuses.get("C1"), "MISMATCH")

        grid = build_table_grid_rows(paper.tables[1])
        self.assertEqual(len(grid), 2)
        tag_rows = build_column_tag_rows(table_meta)
        self.assertEqual(len(tag_rows), 2)
        claim_rows = build_claims_rows(claim_batch, res)
        self.assertEqual(claim_rows[0]["match_status"], "MISMATCH")

    def test_explicit_api_key_required_when_env_absent(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                GeminiAuditClient(api_key="")

    def test_clean_schema_strips_forbidden_keys_recursively(self) -> None:
        import json
        from auditor.llm_client import _clean_schema

        for model_cls in (TableClassificationBatch, ProseClaimBatch):
            raw = model_cls.model_json_schema()
            self.assertIn("additionalProperties", json.dumps(raw))
            cleaned = _clean_schema(raw)
            dumped = json.dumps(cleaned)
            self.assertNotIn("additionalProperties", dumped)
            self.assertNotIn("additional_properties", dumped)
            self.assertNotIn("$schema", dumped)


class TestRowTargetingAndTotalFallback(unittest.TestCase):
    """Regression tests for target_row_label, value_role, and deterministic total_row_index."""

    def test_row_label_matching_and_value_role_guardrails(self) -> None:
        tex = r"""
\documentclass{article}
\begin{document}
\section{Results}
Table~\ref{tab:comp} compares branching fractions across experiments.
We measure $\mathcal{B} = (0.421 \pm 0.0085)\%$.
\begin{table}[h]
\caption{Comparison of branching fractions.}
\label{tab:comp}
\begin{tabular}{lc}
\toprule
Experiment & $\mathcal{B}$ (\%) \\
\midrule
Prior-Exp-A & $0.390 \pm 0.015$ \\
This work & $0.421 \pm 0.0085$ \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"""
        paper = ingest_latex_source(tex, arxiv_id="2307.14585v1")
        table_batch = TableClassificationBatch(tables=[])
        claim_batch = ProseClaimBatch(
            claims=[
                # 1. Central value targeting 'This work' -> MATCH (not compared to Prior-Exp-A)
                QuantitativeClaim(
                    claim_id="C1",
                    source_section="Results",
                    sentence_ref="S2",
                    exact_quote="B = 0.421%",
                    entity_or_model="This work",
                    metric_name="B (%)",
                    claimed_value=0.421,
                    target_table_id="Table 1",
                    target_row_label="This work",
                    value_role="central_value",
                ),
                # 2. Uncertainty role targeting 'This work' -> compared against cell.uncertainty (0.0085), MATCH
                QuantitativeClaim(
                    claim_id="C2",
                    source_section="Results",
                    sentence_ref="S2",
                    exact_quote="stat uncertainty 0.0085%",
                    entity_or_model="This work",
                    metric_name="B (%)",
                    claimed_value=0.0085,
                    target_table_id="Table 1",
                    target_row_label="This work",
                    value_role="stat_uncertainty",
                ),
                # 3. Unmatched target_row_label -> MUST be skipped, never false-positive mismatch
                QuantitativeClaim(
                    claim_id="C3",
                    source_section="Results",
                    sentence_ref="S2",
                    exact_quote="other channel 0.123%",
                    entity_or_model="Channel X",
                    metric_name="B (%)",
                    claimed_value=0.123,
                    target_table_id="Table 1",
                    target_row_label="Nonexistent Row",
                    value_role="central_value",
                ),
            ],
            abstract_body_alignment=[],
        )

        result = run_all_checks(paper, table_batch, claim_batch)
        mismatches = [f for f in result.findings if f.rule_id == "PROSE_TABLE_MISMATCH"]
        self.assertEqual(mismatches, [])
        self.assertEqual(result.claim_statuses["C1"], "MATCH")
        self.assertEqual(result.claim_statuses["C2"], "MATCH")
        self.assertEqual(result.claim_statuses["C3"], "CELL_NOT_LOCATED")
        self.assertTrue(any("C3" in s.target for s in result.skipped_rules))

    def test_deterministic_total_row_fallback(self) -> None:
        tex = r"""
\documentclass{article}
\begin{document}
\section{Yields}
See Table~\ref{tab:st}.
\begin{table}[h]
\caption{Single-tag yields and systematic uncertainties.}
\label{tab:st}
\begin{tabular}{lcc}
\toprule
Tag mode & $N_{\rm ST}^i$ & Syst. (\%) \\
\midrule
Mode A & 50000 & 3.0 \\
Mode B & 87317 & 4.0 \\
Total & 13717 & 5.0 \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"""
        paper = ingest_latex_source(tex, arxiv_id="2307.14585v1")
        # Intentionally set has_total_row=False, total_row_index=None to test deterministic fallback!
        table_batch = TableClassificationBatch(
            tables=[
                TableMetadata(
                    table_id="Table 1",
                    has_total_row=False,
                    total_row_index=None,
                    columns=[
                        ColumnTag(col_index=0, header_name="Tag mode", semantic_type=ColumnSemanticType.identifier_or_text, reasoning="Tag"),
                        ColumnTag(col_index=1, header_name="N_ST^i", semantic_type=ColumnSemanticType.linear_sum, reasoning="Additive yields"),
                        ColumnTag(col_index=2, header_name="Syst. (%)", semantic_type=ColumnSemanticType.quadrature_error, reasoning="Independent errors"),
                    ],
                )
            ]
        )
        result = run_all_checks(paper, table_batch, ProseClaimBatch(claims=[], abstract_body_alignment=[]))
        math_findings = [f for f in result.findings if f.rule_id == "TYPED_COLUMN_MATH"]
        # Linear sum catches 50000 + 87317 = 137317 != 13717; quadrature 3^2+4^2=5^2 passes!
        self.assertEqual(len(math_findings), 1)
        self.assertIn("linear sum", math_findings[0].title)
