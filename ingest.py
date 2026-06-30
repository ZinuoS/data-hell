"""
ingest.py — find the true data rectangle in messy Excel/CSV files.

Handles: title rows, merged cells, multi-row headers, subtotal rows, footnotes,
empty leading rows/columns. Uses openpyxl for structural analysis, then hands
off a clean rectangular DataFrame to the rest of the pipeline.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import openpyxl
import pandas as pd

# A row is "data-like" if it has this fraction of non-empty cells
_MIN_DATA_DENSITY   = 0.3
# A row with this many or more non-numeric non-empty cells is "header-like"
_HEADER_STRING_RATIO = 0.5
# Subtotal / footnote row detection
_SUBTOTAL_PATTERNS = re.compile(
    r"^\s*(total|subtotal|grand total|sum|average|avg|note|footnote|\*|\d+\s*\.\s*[a-z])",
    re.IGNORECASE,
)
# Max rows to scan for the header (title rows + blank rows often precede data)
_MAX_HEADER_SCAN_ROWS = 30


def load_file(path: str | Path, sheet_name: Optional[str | int] = None) -> pd.DataFrame:
    """
    Entry point. Auto-detects file format. Returns a clean rectangular DataFrame
    with a single row of string column headers and uniform data rows.
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix in (".xlsx", ".xls", ".xlsm", ".xlsb"):
        return _load_excel(p, sheet_name)
    elif suffix in (".csv", ".tsv", ".txt"):
        return _load_csv(p, suffix)
    else:
        # Try CSV as fallback
        try:
            return _load_csv(p, ".csv")
        except Exception as e:
            raise ValueError(f"Unsupported file type {suffix}: {e}") from e


def _load_excel(path: Path, sheet_name: Optional[str | int]) -> pd.DataFrame:
    """Load Excel, detect the true data rectangle using openpyxl structure analysis."""
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[sheet_name] if sheet_name else wb.active

    # Collect all cell values into a list-of-lists (merged cells flattened)
    rows: list[list] = []
    for row in ws.iter_rows():
        rows.append([_cell_value(cell) for cell in row])

    if not rows:
        raise ValueError(f"Sheet '{ws.title}' in {path} is empty.")

    raw_df = pd.DataFrame(rows)
    return _find_and_extract_data(raw_df, source=str(path))


def _cell_value(cell) -> object:
    """Extract value from an openpyxl cell, returning None for empty/merged."""
    v = cell.value
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        return v if v else None
    return v


def _load_csv(path: Path, suffix: str) -> pd.DataFrame:
    """Load CSV/TSV, skip obvious title/blank rows, detect header row."""
    sep = "\t" if suffix == ".tsv" else ","

    # Read raw without assuming header to allow our own header detection
    raw = pd.read_csv(path, sep=sep, header=None, dtype=str, keep_default_na=False,
                      encoding_errors="replace")
    raw = raw.replace("", np.nan)
    return _find_and_extract_data(raw, source=str(path))


def _find_and_extract_data(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Given a raw DataFrame (no assumed header), locate:
      - header_row: index of the row containing column names
      - data_start: first data row after header
      - data_end:   last data row (exclude subtotals/footnotes at bottom)
    Returns a clean DataFrame with string column names.
    """
    n_rows, n_cols = raw.shape

    # ── Strip entirely empty leading/trailing columns ────────────────────────
    col_non_null = raw.notna().sum(axis=0)
    keep_cols = col_non_null[col_non_null > 0].index
    if len(keep_cols) == 0:
        raise ValueError(f"No data found in {source}")
    raw = raw[keep_cols].reset_index(drop=True)
    n_rows, n_cols = raw.shape

    # ── Identify header row ───────────────────────────────────────────────────
    header_row_idx = _find_header_row(raw, max_scan=min(_MAX_HEADER_SCAN_ROWS, n_rows))

    # ── Identify data rows ────────────────────────────────────────────────────
    data_start = header_row_idx + 1
    data_end = _find_data_end(raw, data_start, n_rows)

    if data_end <= data_start:
        raise ValueError(f"No data rows found after header in {source}")

    # ── Extract header ─────────────────────────────────────────────────────────
    header_series = raw.iloc[header_row_idx]
    # Handle multi-row headers by collapsing into one row
    if header_row_idx > 0:
        prev_row = raw.iloc[header_row_idx - 1]
        merged_header = []
        for i, (prev, curr) in enumerate(zip(prev_row, header_series)):
            if pd.notna(prev) and str(prev).strip():
                prefix = str(prev).strip()
                suffix = str(curr).strip() if pd.notna(curr) and str(curr).strip() else ""
                merged_header.append(f"{prefix} {suffix}".strip() if suffix else prefix)
            else:
                merged_header.append(str(curr).strip() if pd.notna(curr) else f"col_{i}")
        headers = merged_header
    else:
        headers = [
            str(v).strip() if pd.notna(v) and str(v).strip() else f"col_{i}"
            for i, v in enumerate(header_series)
        ]

    # Deduplicate column names
    headers = _deduplicate_headers(headers)

    # ── Extract data rectangle ─────────────────────────────────────────────────
    data = raw.iloc[data_start:data_end].copy()
    data.columns = headers
    data = data.reset_index(drop=True)

    # Drop rows that are >90% empty (blank spacer rows inside the data area)
    density = data.notna().mean(axis=1)
    data = data[density > 0.1].reset_index(drop=True)

    return data


def _find_header_row(raw: pd.DataFrame, max_scan: int) -> int:
    """
    Heuristic: scan from top, find the first row that looks like a header.
    A header row has:
    - high density of non-null values
    - high fraction of string (non-numeric) values
    - short, label-like cell content
    Returns the row index.
    """
    n_cols = raw.shape[1]
    best_idx = 0
    best_score = -1.0

    for i in range(max_scan):
        row = raw.iloc[i]
        non_null = row.notna().sum()
        if non_null == 0:
            continue

        density = non_null / n_cols

        # Count cells that are string-like (not parseable as float)
        string_count = 0
        for v in row:
            if pd.notna(v):
                try:
                    float(str(v).replace(",", ""))
                except ValueError:
                    string_count += 1

        string_ratio = string_count / non_null if non_null else 0.0

        # Prefer rows with high density AND high string ratio
        score = density * 0.4 + string_ratio * 0.6
        if score > best_score:
            best_score = score
            best_idx = i

        # Stop early if we found a clearly good header row
        if score > 0.8 and i > 0:
            break

    return best_idx


def _find_data_end(raw: pd.DataFrame, data_start: int, n_rows: int) -> int:
    """
    Walk from the bottom up to find where real data ends.
    Exclude:
    - Trailing empty rows
    - Subtotal / footnote rows (matched by _SUBTOTAL_PATTERNS)
    """
    end = n_rows
    for i in range(n_rows - 1, data_start - 1, -1):
        row = raw.iloc[i]
        non_null = row.dropna()
        if len(non_null) == 0:
            end = i
            continue
        # Check first non-null string cell for subtotal/footnote pattern
        first_str = str(non_null.iloc[0]).strip()
        if _SUBTOTAL_PATTERNS.match(first_str):
            end = i
            continue
        # Otherwise this row is real data
        break
    return end


def _deduplicate_headers(headers: list[str]) -> list[str]:
    """Append _2, _3, etc. to duplicate header names."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for h in headers:
        if h in seen:
            seen[h] += 1
            result.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 1
            result.append(h)
    return result


def list_sheets(path: str | Path) -> list[str]:
    """Return sheet names for an Excel file (for multi-sheet handling)."""
    p = Path(path)
    wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
    names = wb.sheetnames
    wb.close()
    return names
