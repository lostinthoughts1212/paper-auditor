"""arXiv LaTeX source fetcher, flattener, lossless table parser, and prose extractor."""

from __future__ import annotations

import gzip
import io
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

DEFAULT_USER_AGENT = "paper-auditor/0.1.0 (+https://github.com/paper-auditor; polite-research-audit)"

_ROMAN_PAIRS = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]


def normalize_arxiv_id(raw: str) -> str:
    """Strip arXiv URL prefixes, 'arXiv:' tags, trailing '.pdf', and query strings."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    # Strip query string or fragment
    cleaned = re.split(r"[?#]", cleaned, maxsplit=1)[0].strip()
    # Strip full URL prefixes such as https://arxiv.org/abs/..., /pdf/..., /e-print/..., /src/..., /html/...
    cleaned = re.sub(
        r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf|e-print|src|html|format)/",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip bare domain prefix if user pasted https://arxiv.org/<id>
    cleaned = re.sub(r"^https?://(?:www\.)?arxiv\.org/?", "", cleaned, flags=re.IGNORECASE)
    # Strip leading 'arXiv:' prefix
    cleaned = re.sub(r"^arxiv:\s*", "", cleaned, flags=re.IGNORECASE)
    # Strip trailing .pdf or slashes
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE).strip("/")
    return cleaned


def int_to_roman(num: int) -> str:
    """Convert a positive integer to uppercase Roman numerals."""
    if num <= 0:
        return str(num)
    out: list[str] = []
    remaining = num
    for val, sym in _ROMAN_PAIRS:
        while remaining >= val:
            out.append(sym)
            remaining -= val
    return "".join(out)


def roman_to_int(roman: str) -> Optional[int]:
    """Convert a Roman numeral string to an integer, or None if invalid."""
    s = roman.strip().upper()
    if not s or not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        v = values[ch]
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


class ParsedCell(BaseModel):
    """Normalized representation of a single LaTeX table cell."""

    raw_text: str
    clean_text: str
    numeric_value: Optional[float] = None
    uncertainty: Optional[float] = None
    power_of_10: int = 0
    decimal_places: Optional[int] = None
    is_percent: bool = False
    is_empty: bool = False


class ParsedTable(BaseModel):
    """Structured table extracted strictly from a captioned LaTeX table environment."""

    table_index: int
    table_id: str
    roman_id: str
    label: Optional[str] = None
    caption: str
    headers: list[str] = Field(default_factory=list)
    rows: list[list[ParsedCell]] = Field(default_factory=list)
    raw_latex: str = ""
    in_appendix: bool = False


class NumberedSentence(BaseModel):
    """Single numbered prose sentence preserving section context and LaTeX refs."""

    sentence_ref: str
    section: str
    text: str
    refs: list[str] = Field(default_factory=list)


class ParsedPaper(BaseModel):
    """Complete parsed representation of an arXiv LaTeX manuscript."""

    arxiv_id: str
    abstract: str
    sections: dict[str, str] = Field(default_factory=dict)
    sentences: list[NumberedSentence] = Field(default_factory=list)
    tables: list[ParsedTable] = Field(default_factory=list)
    body_without_tables: str = ""
    flattened_tex: str = ""
    merged_tex_files: int = 1


def strip_latex_comments(tex: str) -> str:
    """Strip unescaped LaTeX comments (%...) while preserving escaped \\%."""
    cleaned_lines: list[str] = []
    for line in tex.splitlines():
        out_chars: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "%":
                bs_count = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs_count += 1
                    j -= 1
                if bs_count % 2 == 0:
                    break
            out_chars.append(ch)
            i += 1
        cleaned_lines.append("".join(out_chars))
    return "\n".join(cleaned_lines)


def _safe_extract_tar(tar: tarfile.TarFile, dest_dir: Path) -> None:
    """Safely extract tar members preventing directory traversal."""
    dest_resolved = dest_dir.resolve()
    for member in tar.getmembers():
        if not (member.isfile() or member.isdir()):
            continue
        target = (dest_dir / member.name).resolve()
        if not str(target).startswith(str(dest_resolved)):
            continue
        tar.extract(member, path=dest_dir)


def download_arxiv_source(
    arxiv_id: str,
    cache_dir: Path = Path(".cache/arxiv"),
    user_agent: str = DEFAULT_USER_AGENT,
    timeout: int = 30,
    use_cache: bool = True,
) -> Path:
    """Download and cache an arXiv e-print source bundle, handling .tar.gz or single gzipped .tex."""
    canonical_id = normalize_arxiv_id(arxiv_id)
    safe_id = canonical_id.replace("/", "_")
    paper_dir = cache_dir / safe_id
    extracted_dir = paper_dir / "src"

    if use_cache and extracted_dir.exists() and any(extracted_dir.rglob("*.tex")):
        return extracted_dir

    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://arxiv.org/e-print/{canonical_id}"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()

    bundle_path = paper_dir / "source_bundle"
    bundle_path.write_bytes(raw_bytes)

    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tar:
            _safe_extract_tar(tar, extracted_dir)
        if any(extracted_dir.rglob("*.tex")):
            return extracted_dir
    except (tarfile.TarError, EOFError, OSError):
        pass

    if raw_bytes[:2] == b"\x1f\x8b":
        try:
            decompressed = gzip.decompress(raw_bytes)
            (extracted_dir / "main.tex").write_bytes(decompressed)
            return extracted_dir
        except OSError:
            pass

    (extracted_dir / "main.tex").write_bytes(raw_bytes)
    return extracted_dir


def find_root_tex(source_dir: Path) -> Path:
    """Locate the root .tex file containing both \\documentclass and \\begin{document}."""
    tex_files = sorted(source_dir.rglob("*.tex"))
    if not tex_files:
        raise FileNotFoundError(f"No .tex files found in {source_dir}")

    candidates: list[tuple[int, Path]] = []
    for path in tex_files:
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        stripped = strip_latex_comments(raw)
        has_docclass = bool(re.search(r"\\documentclass\b", stripped))
        has_begin_doc = bool(re.search(r"\\begin\{document\}", stripped))
        if has_docclass and has_begin_doc:
            depth = len(path.relative_to(source_dir).parts)
            candidates.append((depth, path))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1].name))
        return candidates[0][1]

    return max(tex_files, key=lambda p: p.stat().st_size)


def _resolve_include_path(base_dir: Path, root_dir: Path, target: str) -> Optional[Path]:
    """Resolve an \\input{target} or \\include{target} file path."""
    cleaned = target.strip().strip('"').strip("'")
    if not cleaned:
        return None
    candidates = [
        base_dir / cleaned,
        base_dir / f"{cleaned}.tex",
        root_dir / cleaned,
        root_dir / f"{cleaned}.tex",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def flatten_latex_with_count(
    root_tex_path: Path,
    _visited: Optional[set[Path]] = None,
    _root_dir: Optional[Path] = None,
) -> tuple[str, int]:
    """Recursively inline \\input{...} and \\include{...} and return (flattened_tex, merged_file_count)."""
    resolved = root_tex_path.resolve()
    visited = set() if _visited is None else _visited
    root_dir = resolved.parent if _root_dir is None else _root_dir

    if resolved in visited:
        return "", len(visited)
    visited.add(resolved)

    raw_text = resolved.read_text(encoding="utf-8", errors="ignore")
    cleaned = strip_latex_comments(raw_text)

    include_pattern = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")

    def _replace(match: re.Match[str]) -> str:
        target = match.group(1)
        inc_path = _resolve_include_path(resolved.parent, root_dir, target)
        if inc_path is None:
            return ""
        child_tex, _ = flatten_latex_with_count(inc_path, visited, root_dir)
        return "\n" + child_tex + "\n"

    flattened = include_pattern.sub(_replace, cleaned)
    return flattened, len(visited)


def flatten_latex(root_tex_path: Path, _visited: Optional[set[Path]] = None, _root_dir: Optional[Path] = None) -> str:
    """Recursively inline \\input{...} and \\include{...} statements in reading order."""
    flattened, _ = flatten_latex_with_count(root_tex_path, _visited, _root_dir)
    return flattened


def _extract_braced_arg(text: str, start_idx: int) -> tuple[Optional[str], int]:
    """Extract a balanced {...} argument starting at or after start_idx."""
    n = len(text)
    i = start_idx
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "{":
        return None, start_idx
    depth = 0
    begin = i + 1
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i], i + 1
        i += 1
    return None, start_idx


def _extract_command_arg(text: str, command: str) -> Optional[str]:
    """Find \\command[opt]{arg} and return the balanced {arg} content."""
    pattern = re.compile(rf"\\{command}\b\s*(?:\[[^\]]*\])?\s*")
    m = pattern.search(text)
    if not m:
        return None
    arg, _ = _extract_braced_arg(text, m.end())
    return arg


def _strip_formatting_macros(text: str) -> str:
    """Unwrap common LaTeX text/math styling macros while preserving inner content."""
    s = text.strip()
    s = re.sub(r"\\SI\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1 \2", s)
    unwrap_macros = (
        r"textbf|mathbf|textit|mathit|text|mathrm|textrm|emph|underline|num|"
        r"textcolor\{[^{}]*\}|color\{[^{}]*\}|cellcolor\{[^{}]*\}|hl|bf|it|sc|"
        r"boldsymbol|bm|mathcal|mathsf|texttt|small|footnotesize|scriptsize|tiny"
    )
    pattern = re.compile(rf"\\(?:{unwrap_macros})\s*\{{([^{{}}]*)\}}")
    for _ in range(6):
        new_s = pattern.sub(r"\1", s)
        if new_s == s:
            break
        s = new_s

    s = re.sub(r"\\textsuperscript\{[^{}]*\}", "", s)
    s = re.sub(r"\$\s*\^\{?[\\a-zA-Z*†‡§]+\}?\s*\$", "", s)
    s = re.sub(r"\^\{?(?:\\dagger|\\ddagger|\\ast|\*|†|‡)\}?$", "", s)
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad|enspace|thinspace|phantom\{[^{}]*\}|hphantom\{[^{}]*\})", "", s)
    s = s.replace("~", " ")
    s = s.replace(r"\%", "%")
    s = s.replace("$", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _count_decimal_places(num_str: str) -> int:
    """Return number of digits after the decimal point in a numeric literal."""
    cleaned = num_str.replace(",", "").strip()
    if "." not in cleaned:
        return 0
    frac = cleaned.split(".", 1)[1]
    frac = re.split(r"[eE]", frac, maxsplit=1)[0]
    return len(re.sub(r"\D", "", frac))


def parse_numeric_cell(raw_text: str) -> ParsedCell:
    """Normalize a LaTeX table cell and extract numeric value, uncertainty, and precision."""
    clean = _strip_formatting_macros(raw_text)

    empty_tokens = {"", "-", "--", "---", "—", "–", "−", "n/a", "na", "nan", "null", "none", "."}
    if clean.lower() in empty_tokens:
        return ParsedCell(raw_text=raw_text, clean_text=clean, is_empty=True)

    is_percent = "%" in clean
    work = clean.replace("%", "").strip()
    work = work.replace("−", "-").replace("–", "-")
    work = re.sub(r"(?<=\d),(?=\d{3}\b)", "", work)

    power_of_10 = 0
    pow_match = re.search(
        r"(?:\\times|×|x|\*)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        work,
        flags=re.IGNORECASE,
    )
    if pow_match:
        power_of_10 = int(pow_match.group(1))
        work = work[: pow_match.start()].strip()
        if work.startswith("(") and work.endswith(")"):
            work = work[1:-1].strip()

    pm_match = re.match(
        r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:\\pm|±|\+/-)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        work,
    )
    if pm_match:
        val_str, unc_str = pm_match.group(1), pm_match.group(2)
        val = float(val_str)
        unc = abs(float(unc_str))
        dec = _count_decimal_places(val_str)
        if "e" in val_str.lower() and power_of_10 == 0:
            mant, exp = re.split(r"[eE]", val_str, maxsplit=1)
            val = float(mant)
            power_of_10 = int(exp)
            dec = _count_decimal_places(mant)
        return ParsedCell(
            raw_text=raw_text,
            clean_text=clean,
            numeric_value=val,
            uncertainty=unc,
            power_of_10=power_of_10,
            decimal_places=dec,
            is_percent=is_percent,
            is_empty=False,
        )

    asym_match = re.match(
        r"^([+-]?\d+(?:\.\d+)?)\s*\^\{\s*\+?(\d+(?:\.\d+)?)\s*\}\s*_\{\s*-?(\d+(?:\.\d+)?)\s*\}",
        work,
    )
    if asym_match:
        val_str = asym_match.group(1)
        up = float(asym_match.group(2))
        down = float(asym_match.group(3))
        return ParsedCell(
            raw_text=raw_text,
            clean_text=clean,
            numeric_value=float(val_str),
            uncertainty=max(up, down),
            power_of_10=power_of_10,
            decimal_places=_count_decimal_places(val_str),
            is_percent=is_percent,
            is_empty=False,
        )

    plain_match = re.match(
        r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s*\(\s*(\d+(?:\.\d+)?)\s*\))?$",
        work,
    )
    if plain_match:
        val_str = plain_match.group(1)
        paren_str = plain_match.group(2)
        dec = _count_decimal_places(val_str)
        if "e" in val_str.lower() and power_of_10 == 0:
            mant, exp = re.split(r"[eE]", val_str, maxsplit=1)
            val = float(mant)
            power_of_10 = int(exp)
            dec = _count_decimal_places(mant)
        else:
            val = float(val_str)
        unc = float(paren_str) if paren_str is not None else None
        return ParsedCell(
            raw_text=raw_text,
            clean_text=clean,
            numeric_value=val,
            uncertainty=unc,
            power_of_10=power_of_10,
            decimal_places=dec,
            is_percent=is_percent,
            is_empty=False,
        )

    return ParsedCell(raw_text=raw_text, clean_text=clean, is_empty=False)


def _split_unescaped(text: str, sep: str) -> list[str]:
    """Split text on sep when not escaped by an odd number of backslashes."""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    sep_len = len(sep)
    while i < n:
        if text[i : i + sep_len] == sep:
            bs = 0
            j = i - 1
            while j >= 0 and text[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                parts.append("".join(buf))
                buf = []
                i += sep_len
                continue
        buf.append(text[i])
        i += 1
    parts.append("".join(buf))
    return parts


def _parse_tabular_grid(tabular_body: str) -> tuple[list[str], list[list[ParsedCell]]]:
    """Parse a LaTeX tabular body into header strings and normalized data rows."""
    body = tabular_body.replace(r"\tabularnewline", r"\\")
    raw_lines = re.split(r"\\\\\s*(?:\[[^\]]*\])?", body)

    parsed_raw_rows: list[tuple[bool, list[str]]] = []
    header_split_idx: Optional[int] = None
    active_multirows: dict[int, tuple[int, str]] = {}

    for raw_line in raw_lines:
        had_midrule = bool(re.search(r"\\(?:midrule|hline)\b", raw_line))
        line = re.sub(
            r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^{}]*\}|cmidrule(?:\([^)]*\))?\{[^{}]*\}|"
            r"addlinespace(?:\[[^\]]*\])?|rowcolor\{[^{}]*\}|noalign\{[^{}]*\})",
            "",
            raw_line,
        ).strip()

        if had_midrule and parsed_raw_rows and header_split_idx is None:
            header_split_idx = len(parsed_raw_rows)

        if not line:
            if had_midrule and parsed_raw_rows and header_split_idx is None:
                header_split_idx = len(parsed_raw_rows)
            continue

        raw_cells = _split_unescaped(line, "&")
        expanded_cells: list[str] = []
        col_idx = 0

        for cell in raw_cells:
            cell_s = cell.strip()
            mc_match = re.match(r"\\multicolumn\s*\{(\d+)\}\s*\{[^{}]*\}\s*", cell_s)
            if mc_match:
                span = max(1, int(mc_match.group(1)))
                content, _ = _extract_braced_arg(cell_s, mc_match.end())
                content_s = content.strip() if content is not None else ""
                for s_i in range(span):
                    expanded_cells.append(content_s if s_i == 0 else "")
                    col_idx += 1
                continue

            mr_match = re.match(r"\\multirow\s*\{(-?\d+)\}\s*\{[^{}]*\}\s*", cell_s)
            if mr_match:
                span = abs(int(mr_match.group(1)))
                content, _ = _extract_braced_arg(cell_s, mr_match.end())
                content_s = content.strip() if content is not None else ""
                expanded_cells.append(content_s)
                if span > 1:
                    active_multirows[col_idx] = (span - 1, content_s)
                col_idx += 1
                continue

            if not cell_s and col_idx in active_multirows:
                rem, mr_text = active_multirows[col_idx]
                expanded_cells.append(mr_text)
                if rem <= 1:
                    del active_multirows[col_idx]
                else:
                    active_multirows[col_idx] = (rem - 1, mr_text)
            else:
                if col_idx in active_multirows:
                    rem, mr_text = active_multirows[col_idx]
                    if rem <= 1:
                        del active_multirows[col_idx]
                    else:
                        active_multirows[col_idx] = (rem - 1, mr_text)
                expanded_cells.append(cell_s)
            col_idx += 1

        parsed_raw_rows.append((False, expanded_cells))

    if not parsed_raw_rows:
        return [], []

    if header_split_idx is None or header_split_idx == 0:
        header_split_idx = 1

    header_rows = [r for _, r in parsed_raw_rows[:header_split_idx]]
    data_raw_rows = [r for _, r in parsed_raw_rows[header_split_idx:]]

    max_cols = max((len(r) for _, r in parsed_raw_rows), default=0)

    headers: list[str] = []
    for c in range(max_cols):
        pieces: list[str] = []
        for hr in header_rows:
            if c < len(hr):
                cleaned = _strip_formatting_macros(hr[c])
                if cleaned and (not pieces or pieces[-1] != cleaned):
                    pieces.append(cleaned)
        headers.append(" / ".join(pieces) if pieces else f"col_{c}")

    data_rows: list[list[ParsedCell]] = []
    for dr in data_raw_rows:
        padded = dr + [""] * (max_cols - len(dr))
        data_rows.append([parse_numeric_cell(cell) for cell in padded[:max_cols]])

    return headers, data_rows


def _extract_tabular_body(table_env_text: str) -> Optional[str]:
    """Extract the inner body of a tabular / tabular* / tabularx environment."""
    begin_match = re.search(
        r"\\begin\{(tabular\*?|tabularx)\}(?:\s*\[[^\]]*\])?",
        table_env_text,
    )
    if not begin_match:
        return None
    env_name = begin_match.group(1)
    idx = begin_match.end()

    num_args = 2 if env_name in ("tabular*", "tabularx") else 1
    for _ in range(num_args):
        _, next_idx = _extract_braced_arg(table_env_text, idx)
        idx = next_idx

    end_token = f"\\end{{{env_name}}}"
    end_idx = table_env_text.find(end_token, idx)
    if end_idx == -1:
        return None
    return table_env_text[idx:end_idx]


def extract_tables(flattened_tex: str) -> list[ParsedTable]:
    """Losslessly extract ONLY captioned numbered table environments (no phantom tables)."""
    appendix_match = re.search(r"\\appendix\b", flattened_tex)
    appendix_pos = appendix_match.start() if appendix_match else len(flattened_tex)

    table_pattern = re.compile(
        r"\\begin\{(table\*?|sidewaystable\*?)\}(.*?)\\end\{\1\}",
        flags=re.DOTALL,
    )

    tables: list[ParsedTable] = []
    table_num = 0

    for match in table_pattern.finditer(flattened_tex):
        env_body = match.group(2)

        caption_raw = _extract_command_arg(env_body, "caption")
        if caption_raw is None:
            continue

        tabular_body = _extract_tabular_body(env_body)
        if tabular_body is None:
            continue

        headers, rows = _parse_tabular_grid(tabular_body)
        if not headers and not rows:
            continue

        table_num += 1
        label = _extract_command_arg(env_body, "label")
        caption_clean = _strip_formatting_macros(caption_raw)

        tables.append(
            ParsedTable(
                table_index=table_num,
                table_id=f"Table {table_num}",
                roman_id=f"Table {int_to_roman(table_num)}",
                label=label.strip() if label else None,
                caption=caption_clean,
                headers=headers,
                rows=rows,
                raw_latex=match.group(0),
                in_appendix=match.start() > appendix_pos,
            )
        )

    return tables


def _split_into_sentences(text: str) -> list[str]:
    """Split cleaned LaTeX prose into sentences while preserving \\ref{...} and decimals."""
    protected = re.sub(r"\b(Fig|Tab|Eq|Sec|Ref|al|vs|e\.g|i\.e|Dr|Mr|Ms)\.", r"\1<DOT>", text)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DEC>\2", protected)

    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\(\[])", protected)
    sentences: list[str] = []
    for s in raw_sents:
        restored = s.replace("<DOT>", ".").replace("<DEC>", ".")
        restored = re.sub(r"\s+", " ", restored).strip()
        if len(restored) >= 3:
            sentences.append(restored)
    return sentences


def extract_prose(flattened_tex: str) -> tuple[str, dict[str, str], list[NumberedSentence], str]:
    """Extract abstract, section map, numbered sentences (S1, S2, ...), and table-stripped body."""
    doc_match = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", flattened_tex, flags=re.DOTALL)
    body = doc_match.group(1) if doc_match else flattened_tex

    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.DOTALL)
    abstract_raw = abs_match.group(1).strip() if abs_match else ""
    abstract_clean = re.sub(r"\s+", " ", abstract_raw).strip()

    body_no_tables = re.sub(
        r"\\begin\{(table\*?|sidewaystable\*?)\}.*?\\end\{\1\}",
        " ",
        body,
        flags=re.DOTALL,
    )
    body_for_sections = re.sub(
        r"\\begin\{abstract\}.*?\\end\{abstract\}",
        " ",
        body_no_tables,
        flags=re.DOTALL,
    )

    sentences: list[NumberedSentence] = []
    sent_counter = 0
    ref_pattern = re.compile(r"\\(?:ref|autoref|cref|Cref|tabref|pageref)\{([^}]+)\}")

    if abstract_clean:
        for s in _split_into_sentences(abstract_clean):
            sent_counter += 1
            sentences.append(
                NumberedSentence(
                    sentence_ref=f"S{sent_counter}",
                    section="Abstract",
                    text=s,
                    refs=ref_pattern.findall(s),
                )
            )

    sec_pattern = re.compile(r"\\(section|subsection)\*?\s*\{")
    matches = list(sec_pattern.finditer(body_for_sections))

    sections: dict[str, str] = {}
    if abstract_clean:
        sections["Abstract"] = abstract_clean

    if not matches:
        clean_body = re.sub(r"\s+", " ", body_for_sections).strip()
        if clean_body:
            sections["Body"] = clean_body
            for s in _split_into_sentences(clean_body):
                sent_counter += 1
                sentences.append(
                    NumberedSentence(
                        sentence_ref=f"S{sent_counter}",
                        section="Body",
                        text=s,
                        refs=ref_pattern.findall(s),
                    )
                )
        return abstract_clean, sections, sentences, body_no_tables

    for idx, m in enumerate(matches):
        title_raw, content_start = _extract_braced_arg(body_for_sections, m.end() - 1)
        title = _strip_formatting_macros(title_raw or f"Section {idx + 1}")
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_for_sections)
        chunk = body_for_sections[content_start:content_end]
        chunk_clean = re.sub(r"\\(?:maketitle|tableofcontents|clearpage|newpage|centering)\b", " ", chunk)
        chunk_clean = re.sub(r"\s+", " ", chunk_clean).strip()
        if not chunk_clean:
            continue

        sec_key = title
        suffix = 2
        while sec_key in sections:
            sec_key = f"{title} ({suffix})"
            suffix += 1
        sections[sec_key] = chunk_clean

        for s in _split_into_sentences(chunk_clean):
            sent_counter += 1
            sentences.append(
                NumberedSentence(
                    sentence_ref=f"S{sent_counter}",
                    section=sec_key,
                    text=s,
                    refs=ref_pattern.findall(s),
                )
            )

    return abstract_clean, sections, sentences, body_no_tables


def ingest_latex_source(
    flattened_tex: str,
    arxiv_id: str = "local",
    merged_tex_files: int = 1,
) -> ParsedPaper:
    """Parse an already-flattened LaTeX manuscript string into a ParsedPaper."""
    cleaned_tex = strip_latex_comments(flattened_tex)
    tables = extract_tables(cleaned_tex)
    abstract, sections, sentences, body_no_tables = extract_prose(cleaned_tex)
    return ParsedPaper(
        arxiv_id=normalize_arxiv_id(arxiv_id) or arxiv_id,
        abstract=abstract,
        sections=sections,
        sentences=sentences,
        tables=tables,
        body_without_tables=body_no_tables,
        flattened_tex=cleaned_tex,
        merged_tex_files=merged_tex_files,
    )


def ingest_paper(
    arxiv_id: str,
    cache_dir: Path = Path(".cache/arxiv"),
    local_tex_path: Optional[Path] = None,
    use_cache: bool = True,
) -> ParsedPaper:
    """Download (or load local) arXiv LaTeX source, flatten, and parse tables & prose."""
    canonical_id = normalize_arxiv_id(arxiv_id) or arxiv_id.strip()
    if local_tex_path is not None:
        flattened, merged_count = flatten_latex_with_count(local_tex_path)
    else:
        src_dir = download_arxiv_source(
            arxiv_id=canonical_id,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
        root_tex = find_root_tex(src_dir)
        flattened, merged_count = flatten_latex_with_count(root_tex)
    return ingest_latex_source(flattened, arxiv_id=canonical_id, merged_tex_files=merged_count)


TOTAL_ROW_LABEL_REGEX = re.compile(r"^(?:total|sum|all|combined|overall)\b", flags=re.IGNORECASE)


def detect_total_row_index(table: ParsedTable) -> Optional[int]:
    """Deterministically detect a summary/total row index from first-column labels.

    Checks the final row first, then scans remaining rows in reverse order for a
    first-column label matching ^(total|sum|all|combined|overall)\\b (case-insensitive).
    """
    if not table.rows:
        return None
    for r_idx in range(len(table.rows) - 1, -1, -1):
        row = table.rows[r_idx]
        if not row:
            continue
        first_label = row[0].clean_text.strip()
        if first_label and TOTAL_ROW_LABEL_REGEX.match(first_label):
            return r_idx
    return None
