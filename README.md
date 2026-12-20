# Paper Auditor

A modular Python CLI and Streamlit Web GUI tool that fetches raw arXiv LaTeX source bundles, parses tables and quantitative prose losslessly, and runs a **hybrid deterministic + LLM verification pipeline** to catch internal data, transcription, citation, and statistical inconsistencies.

## Core Design Principle

- **LLMs never do arithmetic**: The Gemini API (`google-genai`) is used strictly for semantic column classification (API Call 1, `thinking_level="LOW"`) and structured prose claim extraction & scope alignment (API Call 2, `thinking_level="MEDIUM"`).
- **Python does 100% of parsing and math**: All sums, quadrature error combinations ($\sqrt{\sum x_i^2}$), percentage partitions, rounding-aware prose-vs-table checks, `scipy.stats` p-value recalculations, and GRIM checks run deterministically in Python.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional LaTeX helper:

```bash
pip install -e ".[latex]"
```

## Usage

### Streamlit Web GUI (Recommended — Session-Only API Key)

Launch the local web interface:

```bash
streamlit run src/auditor/app.py
```

Enter your Gemini API key directly in the sidebar (stored strictly in browser session memory, never written to disk or `.env`), pick a model (`gemini-4-hydrogen` or `gemini-3.8-flash`), and either paste an arXiv ID/URL or click one of the built-in benchmark presets.

### CLI Usage

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, then run:

```bash
audit 2307.14585v1 --out report.md
```

Audit with custom cache directory or local `.tex` file:

```bash
audit 2611.15917v1 --cache-dir .cache/arxiv --out reports/2611.15917v1.md
audit local-draft --tex-file path/to/main.tex --out report.md
```

## Architecture

| Module | Responsibility |
| --- | --- |
| `src/auditor/app.py` | Responsive Streamlit Web GUI with session-only API key, live `st.status` progress, 4-card telemetry strip, one-click presets, and tabbed findings/tables/claims/export workspace. |
| `src/auditor/ingest.py` | Polite arXiv e-print downloader with local cache toggle, URL-to-ID normalizer, recursive `\input`/`\include` flattener, lossless `\begin{table}` parser, and numbered prose extractor. |
| `src/auditor/schemas.py` | Strict Pydantic v2 schemas (`ColumnSemanticType`, `TableClassificationBatch`, `ProseClaimBatch`) for Gemini Structured Outputs. |
| `src/auditor/llm_client.py` | `google-genai` client accepting explicit `api_key`, enforcing 2 API calls per paper, exponential backoff, automatic `gemini-4-hydrogen` $\to$ `gemini-3.8-flash` fallback on 429/quota errors, and telemetry. |
| `src/auditor/checks.py` | Deterministic engine for `PROSE_TABLE_MISMATCH`, `TYPED_COLUMN_MATH`, `STRUCTURAL_AND_HYGIENE`, `STATISTICAL_AUDIT` (`scipy.stats` + GRIM), and `ABSTRACT_SCOPE_DRIFT`. |
| `src/auditor/report.py` | Auditable Markdown report generator grouping `[CRITICAL_DISCREPANCY]` and `[SCOPE_AND_CITATION]` findings with exact Python math receipts and a telemetry footer. |
| `src/auditor/cli.py` | `audit` CLI entrypoint wiring ingestion, LLM tagging, deterministic checks, and report generation. |

## Running Tests

Run the offline benchmark and unit test suite (requires no API key or network access):

```bash
pytest -v
# or without pytest:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

To also run optional live arXiv download tests (requires network access):

```bash
RUN_LIVE_ARXIV_TESTS=1 pytest -v
```
