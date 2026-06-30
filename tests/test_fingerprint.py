"""
Tests for fingerprint.py — schema-driven content scoring.
Field names match canonical_schema.yaml exactly.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from fingerprint import (
    compute_fingerprint,
    fingerprint_dataframe,
    score_fingerprint_vs_field,
    score_fingerprint_vs_schema_field,
)
from schema_loader import load_schema

SCHEMA_PATH = Path(__file__).parent.parent / "canonical_schema.yaml"


def s(values) -> pd.Series:
    return pd.Series(values, dtype=object)


@pytest.fixture(scope="module")
def schema():
    return load_schema(SCHEMA_PATH)


@pytest.fixture(scope="module")
def field_by_name(schema):
    return {f.name: f for f in schema.fields}


# ── compute_fingerprint ───────────────────────────────────────────────────────

class TestComputeFingerprint:
    def test_empty_series(self):
        fp = compute_fingerprint("col", s([]))
        assert fp.n_rows == 0
        assert fp.null_rate == 0.0

    def test_all_null(self):
        fp = compute_fingerprint("col", s([None, None, ""]))
        assert fp.null_rate == 1.0
        assert fp.numeric_rate == 0.0

    def test_spread_bps(self):
        vals = [150, 200, 250, 300, 350, 400, 175, 225, 275, 325]
        fp = compute_fingerprint("spread", s(vals))
        assert fp.numeric_rate == pytest.approx(1.0)
        assert fp.looks_like_spread_bps is True
        assert fp.looks_like_price is False
        assert fp.value_min == 150
        assert fp.value_max == 400

    def test_price(self):
        vals = [98.50, 99.0, 100.25, 97.0, 101.5, 98.0, 99.5, 100.0]
        fp = compute_fingerprint("price", s(vals))
        assert fp.looks_like_price is True
        assert fp.looks_like_spread_bps is False

    def test_par_amount(self):
        vals = [5_000_000, 10_000_000, 25_000_000, 7_500_000, 15_000_000]
        fp = compute_fingerprint("par", s(vals))
        assert fp.looks_like_par_usd is True

    def test_coupon_rate_decimal_percent(self):
        vals = [8.25, 7.90, 9.50, 6.75, 8.00]
        fp = compute_fingerprint("coupon", s(vals))
        assert fp.looks_like_rate_pct is True
        assert fp.decimal_places_mean >= 1.0

    def test_cusip_regex_rate(self):
        # Schema regex: ^[0-9A-Z]{8}[0-9]$
        vals = ["037833100", "459200101", "594918104", "023135106", "912828YK0"]
        fp = compute_fingerprint("cusip", s(vals))
        assert fp.cusip_rate > 0.9

    def test_isin_regex_rate(self):
        # Schema regex: ^[A-Z]{2}[0-9A-Z]{9}[0-9]$
        vals = ["US0378331005", "US4592001014", "GB0002634946", "DE0005140008"]
        fp = compute_fingerprint("isin", s(vals))
        assert fp.isin_rate > 0.9

    def test_loanx_id_regex_rate(self):
        # Schema regex: ^[A-Z]{2}[0-9]{6,8}$
        vals = ["LX123456", "BL987654", "LX234567", "BL876543"]
        fp = compute_fingerprint("loanx", s(vals))
        assert fp.lin_rate > 0.5

    def test_moodys_rating_vocabulary(self):
        vals = ["B2", "Ba3", "Caa1", "B1", "Ba2", "B3", "Caa2"]
        fp = compute_fingerprint("rating", s(vals))
        assert fp.rating_overlap > 0.8

    def test_sp_rating_vocabulary(self):
        vals = ["BB+", "BB", "B+", "BBB-", "B", "BB-"]
        fp = compute_fingerprint("rating", s(vals))
        assert fp.rating_overlap > 0.8

    def test_currency_vocabulary(self):
        vals = ["USD", "EUR", "USD", "GBP", "USD"]
        fp = compute_fingerprint("ccy", s(vals))
        assert fp.currency_overlap == pytest.approx(1.0)

    def test_maturity_date_future(self):
        vals = ["2029-06-15", "2031-12-31", "2030-03-01", "2028-09-30"]
        fp = compute_fingerprint("maturity", s(vals))
        assert fp.date_rate == pytest.approx(1.0)

    def test_mixed_nulls(self):
        vals = [100, None, 200, "", 300, None, 400]
        fp = compute_fingerprint("col", s(vals))
        assert fp.null_rate == pytest.approx(3 / 7)
        assert fp.numeric_rate == pytest.approx(1.0)

    def test_thousands_format(self):
        vals = ["1,500", "2,000", "3,500", "500"]
        fp = compute_fingerprint("amt", s(vals))
        assert fp.numeric_rate == pytest.approx(1.0)

    def test_high_cardinality_text(self):
        vals = [f"Company {i}" for i in range(100)]
        fp = compute_fingerprint("issuer", s(vals))
        assert fp.unique_rate == pytest.approx(1.0)
        assert fp.numeric_rate < 0.1

    def test_top_values_capped(self):
        fp = compute_fingerprint("col", s(list(range(100))))
        assert len(fp.top_values) <= 20

    def test_sample_values_capped(self):
        fp = compute_fingerprint("col", s(list(range(500))))
        assert len(fp.sample_values) <= 20


class TestFingerprintDataframe:
    def test_multiple_columns(self):
        df = pd.DataFrame({
            "spread": [150, 200, 250, 300],
            "rating": ["BB+", "BB", "B+", "BBB-"],
            "maturity": ["2029-06-15", "2031-12-31", "2030-03-01", "2028-09-30"],
        })
        fps = fingerprint_dataframe(df)
        assert set(fps.keys()) == {"spread", "rating", "maturity"}
        assert fps["spread"].looks_like_spread_bps is True
        assert fps["rating"].rating_overlap > 0.8
        assert fps["maturity"].date_rate == pytest.approx(1.0)


# ── score_fingerprint_vs_schema_field (schema-driven) ────────────────────────

class TestSchemaFieldScoring:
    def test_spread_matches_spread_bps(self, field_by_name):
        fp = compute_fingerprint("x", s([150, 200, 250, 300, 350]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["spread_bps"])
        assert score > 0.5, f"Expected spread data to score well vs spread_bps, got {score}"

    def test_price_matches_price(self, field_by_name):
        fp = compute_fingerprint("x", s([98.5, 99.0, 100.25, 97.0, 101.5]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["price"])
        assert score > 0.5

    def test_cusip_matches_cusip(self, field_by_name):
        fp = compute_fingerprint("x", s(["037833100", "459200101", "594918104", "023135106"]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["cusip"])
        assert score > 0.7, f"CUSIP values should score high vs cusip field, got {score}"

    def test_isin_matches_isin(self, field_by_name):
        fp = compute_fingerprint("x", s(["US0378331005", "US4592001014", "GB0002634946"]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["isin"])
        assert score > 0.7

    def test_rating_matches_moodys(self, field_by_name):
        fp = compute_fingerprint("x", s(["B2", "Ba3", "Caa1", "B1", "Ba2"]))
        moodys_score = score_fingerprint_vs_schema_field(fp, field_by_name["moodys_rating"])
        spread_score = score_fingerprint_vs_schema_field(fp, field_by_name["spread_bps"])
        assert moodys_score > spread_score

    def test_maturity_matches_date(self, field_by_name):
        fp = compute_fingerprint("x", s(["2029-06-15", "2031-12-31", "2030-03-01"]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["maturity_date"])
        assert score > 0.7

    def test_par_matches_par(self, field_by_name):
        fp = compute_fingerprint("x", s([5_000_000, 10_000_000, 25_000_000]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["par_amount"])
        assert score > 0.4

    def test_issuer_name_matches(self, field_by_name):
        fp = compute_fingerprint("x", s([f"Company {i}" for i in range(50)]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["issuer_name"])
        assert score > 0.3

    def test_currency_vocabulary_match(self, field_by_name):
        fp = compute_fingerprint("x", s(["USD", "EUR", "USD", "GBP", "USD"]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["currency"])
        assert score > 0.5

    def test_coupon_rate_decimal_percent(self, field_by_name):
        fp = compute_fingerprint("x", s([8.25, 7.90, 9.50, 6.75]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["coupon_rate"])
        assert score > 0.4

    def test_spread_does_not_match_price(self, field_by_name):
        fp = compute_fingerprint("x", s([150, 200, 250, 300]))
        spread_score = score_fingerprint_vs_schema_field(fp, field_by_name["spread_bps"])
        price_score  = score_fingerprint_vs_schema_field(fp, field_by_name["price"])
        assert spread_score > price_score

    def test_lien_type_vocabulary(self, field_by_name):
        fp = compute_fingerprint("x", s(["First Lien", "Second Lien", "First Lien", "Unsecured"]))
        score = score_fingerprint_vs_schema_field(fp, field_by_name["lien_type"])
        assert score > 0.3


# ── Backward-compatible string path ──────────────────────────────────────────

class TestLegacyScoring:
    def test_string_field_name_cusip(self):
        fp = compute_fingerprint("x", s(["037833100", "459200101"]))
        score = score_fingerprint_vs_field(fp, "cusip")
        assert score > 0.7

    def test_string_field_name_spread(self):
        fp = compute_fingerprint("x", s([150, 200, 250]))
        score = score_fingerprint_vs_field(fp, "spread_bps")
        assert score > 0.3
