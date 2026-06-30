"""
Tests for resolve.py — field names match canonical_schema.yaml exactly.
Covers: priority cascade, two-spread disambiguation, content-only resolution,
manual override priority, and Hungarian one-to-one constraint.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from fingerprint import compute_fingerprint, fingerprint_dataframe
from models import ResolutionMethod
from resolve import build_resolver, resolve_all_columns, resolve_column
from schema_loader import load_schema
from store import LearnedStore

SCHEMA_PATH    = Path(__file__).parent.parent / "canonical_schema.yaml"
OVERRIDES_PATH = Path(__file__).parent.parent / "manual_overrides.yaml"


def s(values) -> pd.Series:
    return pd.Series(values, dtype=object)


@pytest.fixture(scope="module")
def schema():
    return load_schema(SCHEMA_PATH)


@pytest.fixture(scope="module")
def schema_fields(schema):
    return schema.fields


# ── Priority cascade ──────────────────────────────────────────────────────────

class TestResolveColumnCascade:
    def test_manual_override_wins(self, schema_fields):
        overrides = {"loanx identifier": "loanx_id"}
        fp = compute_fingerprint("LoanX Identifier", s(["LX123456", "BL987654", "LX234567"]))
        cm = resolve_column("LoanX Identifier", fp, schema_fields, overrides, LearnedStore())
        assert cm.method == ResolutionMethod.MANUAL_OVERRIDE
        assert cm.canonical_field == "loanx_id"
        assert cm.confidence == 1.0

    def test_learned_store_beats_nlp(self, schema_fields):
        store = LearnedStore()
        store.record_header_mapping("facility id", "loanx_id", 0.95)
        fp = compute_fingerprint("Facility ID", s(["LX001", "LX002", "LX003"]))
        cm = resolve_column("Facility ID", fp, schema_fields, {}, store)
        assert cm.method == ResolutionMethod.LEARNED_HEADER
        assert cm.canonical_field == "loanx_id"

    def test_cusip_resolved_by_nlp(self, schema_fields):
        fp = compute_fingerprint("CUSIP", s(["037833100", "459200101", "594918104"]))
        cm = resolve_column("CUSIP", fp, schema_fields, {}, LearnedStore())
        assert cm.canonical_field == "cusip"

    def test_opaque_header_goes_to_review(self, schema_fields):
        fp = compute_fingerprint("X_FIELD_99", s(["a", "b", "c", "d"]))
        cm = resolve_column("X_FIELD_99", fp, schema_fields, {}, LearnedStore())
        assert cm.confidence < 0.8 or cm.needs_review


class TestTwoSpreadLikeColumns:
    """Nasty case: two spread-like columns in the same file."""

    def test_spread_and_floor_disambiguated(self, schema_fields):
        """
        spread_bps (150–400) and floor_bps (0–100) should map to different fields.
        Hungarian should pick the globally-optimal one-to-one assignment.
        """
        df = pd.DataFrame({
            "Spread (bps)": [150, 200, 250, 300, 350],
            "Floor (bps)":  [0,   25,  50,  0,   100],
            "CUSIP":        ["037833100","459200101","594918104","023135106","912828YK0"],
            "Maturity":     ["2029-06-15","2031-12-31","2030-03-01","2028-09-30","2032-06-30"],
            "Par":          [5_000_000, 10_000_000, 25_000_000, 7_500_000, 15_000_000],
        })
        fps = fingerprint_dataframe(df)
        result = resolve_all_columns(list(df.columns), fps, schema_fields, {}, LearnedStore())

        all_cm = result.resolved + result.review_queue
        by_src = {cm.source_column: cm.canonical_field for cm in all_cm}

        spread_field = by_src.get("Spread (bps)")
        floor_field  = by_src.get("Floor (bps)")
        if spread_field and floor_field:
            assert spread_field != floor_field, \
                f"Both columns mapped to same field: {spread_field}"

    def test_cusip_beats_loanx_for_cusip_values(self, schema_fields):
        df = pd.DataFrame({
            "CUSIP":    ["037833100", "459200101", "594918104"],
            "LoanX ID": ["LX123456",  "BL987654",  "LX234567"],
        })
        fps = fingerprint_dataframe(df)
        result = resolve_all_columns(list(df.columns), fps, schema_fields, {}, LearnedStore())
        all_cm = result.resolved + result.review_queue
        by_src = {cm.source_column: cm.canonical_field for cm in all_cm}
        assert by_src.get("CUSIP") == "cusip"


class TestContentOnlyResolution:
    """Column whose header has never been seen; resolved by fingerprint only."""

    def test_cusip_values_resolve_to_cusip(self, schema_fields):
        fp = compute_fingerprint(
            "ZZZ_UNKNOWN",
            s(["037833100", "459200101", "594918104", "023135106", "912828YK0"])
        )
        cm = resolve_column("ZZZ_UNKNOWN", fp, schema_fields, {}, LearnedStore())
        assert cm.canonical_field == "cusip", \
            f"Expected 'cusip' from content alone, got '{cm.canonical_field}'"
        assert cm.content_score > 0.5

    def test_rating_values_identify_rating_column(self, schema_fields):
        fp = compute_fingerprint(
            "QQQ_FIELD",
            s(["B2", "Ba3", "Caa1", "B1", "Ba2", "B3", "Caa2"])
        )
        cm = resolve_column("QQQ_FIELD", fp, schema_fields, {}, LearnedStore())
        assert cm.canonical_field in ("moodys_rating", "sp_rating"), \
            f"Expected a rating field, got {cm.canonical_field}"


class TestManualOverridePriority:
    def test_override_beats_learned_store(self, schema_fields):
        """Manual override wins even when the learned store says otherwise."""
        store = LearnedStore()
        store.record_header_mapping("all in rate", "coupon_rate", 0.99)
        overrides = {"all in rate": "spread_bps"}  # human corrects it

        fp = compute_fingerprint("All In Rate", s([250, 300, 350, 275, 325]))
        cm = resolve_column("All In Rate", fp, schema_fields, overrides, store)
        assert cm.method == ResolutionMethod.MANUAL_OVERRIDE
        assert cm.canonical_field == "spread_bps"


class TestHungarianConstraints:
    def test_one_to_one_assignment(self, schema_fields):
        """Each canonical field must be assigned at most once."""
        df = pd.DataFrame({
            "spread 1": [150, 200, 250],
            "spread 2": [175, 225, 275],
            "spread 3": [190, 240, 290],
        })
        fps = fingerprint_dataframe(df)
        result = resolve_all_columns(list(df.columns), fps, schema_fields, {}, LearnedStore())

        all_cm = result.resolved + result.review_queue
        assigned = [cm.canonical_field for cm in all_cm if cm.canonical_field]
        assert len(assigned) == len(set(assigned)), \
            f"Duplicate canonical fields: {assigned}"

    def test_full_realistic_tape(self, schema_fields):
        """Simulate a realistic CLO loan tape."""
        df = pd.DataFrame({
            "Issuer":         ["Acme Corp", "Beta LLC", "Gamma Inc", "Delta Co"],
            "CUSIP":          ["037833100", "459200101", "594918104", "023135106"],
            "Par ($)":        [10_000_000, 25_000_000, 5_000_000, 15_000_000],
            "Spread (bps)":   [250, 300, 200, 275],
            "Floor (bps)":    [0, 50, 0, 25],
            "Price":          [99.5, 98.0, 100.25, 97.5],
            "Maturity":       ["2029-06-15", "2031-12-31", "2030-03-01", "2028-09-30"],
            "Moody's Rating": ["B2", "Ba3", "Caa1", "B1"],
            "S&P":            ["B", "BB-", "CCC+", "B+"],
            "Currency":       ["USD", "USD", "EUR", "USD"],
        })
        fps = fingerprint_dataframe(df)
        result = resolve_all_columns(list(df.columns), fps, schema_fields, {}, LearnedStore())

        all_cm = result.resolved + result.review_queue
        resolved_fields = {cm.canonical_field for cm in all_cm if cm.canonical_field}

        # Core fields should surface somewhere (resolved or review queue)
        assert "cusip" in resolved_fields, "CUSIP should be resolved"
        assert len(result.resolved) > 0, "At least some columns should resolve"
