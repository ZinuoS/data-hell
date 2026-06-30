"""
Golden-file regression harness.

Tests that (messy input -> canonical output) mappings stay stable across refactors.
Fixtures are generated once (or regenerated with --regen-fixtures) and then
compared on every subsequent run.

Usage:
  pytest tests/test_golden.py               # compare against stored golden files
  pytest tests/test_golden.py --regen       # regenerate all golden files
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import PipelineConfig, run_pipeline

FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_DIR   = Path(__file__).parent / "fixtures" / "golden"

SCHEMA_PATH    = Path(__file__).parent.parent / "canonical_schema.yaml"
OVERRIDES_PATH = Path(__file__).parent.parent / "manual_overrides.yaml"


# ── Fixture generators ────────────────────────────────────────────────────────

def _make_standard_tape(path: Path) -> None:
    """Well-formed CSV with realistic CLO loan tape columns."""
    df = pd.DataFrame({
        "Issuer":        ["Acme Corp", "Beta LLC", "Gamma Inc", "Delta Co", "Epsilon SA"],
        "CUSIP":         ["037833100", "459200101", "594918104", "023135106", "912828YK0"],
        "Par ($)":       [10_000_000, 25_000_000, 5_000_000, 15_000_000, 8_000_000],
        "Spread (bps)":  [250, 300, 200, 275, 325],
        "Floor (bps)":   [0, 50, 0, 25, 0],
        "Price":         [99.5, 98.0, 100.25, 97.5, 99.0],
        "Maturity":      ["2029-06-15", "2031-12-31", "2030-03-01", "2028-09-30", "2032-06-30"],
        "S&P":           ["BB+", "BB", "B+", "BBB-", "BB"],
        "Moody's":       ["Ba3", "Ba2", "B1", "Baa3", "Ba2"],
        "Currency":      ["USD", "USD", "EUR", "USD", "GBP"],
    })
    df.to_csv(path, index=False)


def _make_abbreviated_tape(path: Path) -> None:
    """Fixture using finance abbreviations only (no full words)."""
    df = pd.DataFrame({
        "Issuer":     ["Alpha Corp", "Beta Ltd", "Gamma Inc"],
        "LX ID":      ["LX123456", "BL987654", "LX234567"],
        "Par Amt":    [20_000_000, 8_000_000, 12_000_000],
        "Cpn Sprd":   [350, 275, 425],
        "Mdy Rtg":    ["Ba2", "B1", "Ba3"],
        "Mat Dt":     ["2029-06-15", "2031-12-31", "2030-03-01"],
        "Px":         [98.0, 97.5, 99.25],
        "Ccy":        ["USD", "EUR", "USD"],
    })
    df.to_csv(path, index=False)


def _make_messy_excel(path: Path) -> None:
    """
    Fixture with title rows, merged-cell style top rows, and subtotals.
    Written as CSV mimicking the layout (since we need openpyxl for real Excel).
    """
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active

    # Title row
    ws.append(["Acme Capital Management — Q2 2025 Loan Tape", None, None, None, None, None])
    # Blank row
    ws.append([None] * 6)
    # Column headers
    ws.append(["LoanX ID", "Issuer Name", "Par Amount", "Spread Over SOFR (bps)",
               "Maturity Date", "Rating (S&P)"])
    # Data
    data = [
        ["LX100001", "Tech Corp",   15_000_000, 275, "2029-09-30", "BB+"],
        ["LX100002", "Media Group", 22_000_000, 350, "2031-06-30", "BB"],
        ["LX100003", "Retail Co",    8_000_000, 225, "2030-12-31", "BBB-"],
    ]
    for row in data:
        ws.append(row)
    # Subtotal row
    ws.append(["Total", None, 45_000_000, None, None, None])

    wb.save(path)


# ── Generate input fixtures ────────────────────────────────────────────────────

FIXTURE_SPECS = {
    "standard_tape.csv":    _make_standard_tape,
    "abbreviated_tape.csv": _make_abbreviated_tape,
    "messy_excel.xlsx":     _make_messy_excel,
}


def _ensure_fixtures() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name, maker in FIXTURE_SPECS.items():
        p = FIXTURES_DIR / name
        if not p.exists():
            maker(p)


# ── Golden file helpers ───────────────────────────────────────────────────────

def _run_and_collect(fixture_name: str) -> dict:
    """Run pipeline on a fixture and return a dict with column mappings + row count."""
    source = FIXTURES_DIR / fixture_name
    config = PipelineConfig()
    config.schema_path    = SCHEMA_PATH
    config.overrides_path = OVERRIDES_PATH
    config.store_path     = FIXTURES_DIR / "test_learned_store.json"
    config.audit_dir      = FIXTURES_DIR / "audit_logs"
    config.output_dir     = FIXTURES_DIR / "output"

    from schema_loader import load_schema
    schema = load_schema(config.schema_path)
    canonical_df, result = run_pipeline(source, config, schema=schema)

    all_mappings = result.resolved + result.review_queue
    return {
        "source": fixture_name,
        "mappings": {
            cm.source_column: {
                "canonical_field": cm.canonical_field,
                "method":          cm.method.value,
                "tier":            cm.tier.value,
            }
            for cm in sorted(all_mappings, key=lambda c: c.source_column)
        },
        "canonical_columns": list(canonical_df.columns) if canonical_df is not None else [],
        "row_count": len(canonical_df) if canonical_df is not None else 0,
    }


def _golden_path(fixture_name: str) -> Path:
    stem = Path(fixture_name).stem
    return GOLDEN_DIR / f"{stem}_golden.json"


def _save_golden(fixture_name: str, data: dict) -> None:
    _golden_path(fixture_name).write_text(json.dumps(data, indent=2))


def _load_golden(fixture_name: str) -> dict:
    p = _golden_path(fixture_name)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


# ── Pytest hooks ──────────────────────────────────────────────────────────────

def pytest_addoption(parser):
    parser.addoption(
        "--regen", action="store_true", default=False,
        help="Regenerate golden files (overwrite existing)."
    )


@pytest.fixture(scope="session", autouse=True)
def prepare_fixtures():
    _ensure_fixtures()


# ── Parametrized golden tests ─────────────────────────────────────────────────

@pytest.mark.parametrize("fixture_name", list(FIXTURE_SPECS.keys()))
def test_golden(fixture_name: str, request):
    regen = request.config.getoption("--regen", default=False)

    actual = _run_and_collect(fixture_name)

    if regen:
        _save_golden(fixture_name, actual)
        pytest.skip(f"Regenerated golden file for {fixture_name}")

    golden = _load_golden(fixture_name)
    if not golden:
        # First run: generate
        _save_golden(fixture_name, actual)
        pytest.skip(f"Generated golden file for {fixture_name} (first run)")

    # ── Compare ────────────────────────────────────────────────────────────
    assert actual["row_count"] == golden["row_count"], (
        f"{fixture_name}: row count changed {golden['row_count']} -> {actual['row_count']}"
    )

    actual_fields = {
        col: v["canonical_field"]
        for col, v in actual["mappings"].items()
    }
    golden_fields = {
        col: v["canonical_field"]
        for col, v in golden["mappings"].items()
    }

    regressions = {
        col: f"{golden_fields[col]!r} -> {actual_fields.get(col)!r}"
        for col in golden_fields
        if golden_fields[col] != actual_fields.get(col)
    }

    assert not regressions, (
        f"{fixture_name}: canonical field regressions detected:\n"
        + "\n".join(f"  {col}: {diff}" for col, diff in regressions.items())
    )

    # Check no new columns disappeared
    missing = set(golden["canonical_columns"]) - set(actual["canonical_columns"])
    assert not missing, (
        f"{fixture_name}: canonical columns disappeared: {missing}"
    )
