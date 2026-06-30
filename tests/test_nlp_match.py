"""
Tests for nlp_match.py — field names match canonical_schema.yaml.
Covers: normalization, abbreviation expansion, token-set scoring,
typo correction, and full match_header ranking.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from nlp_match import (
    CANONICAL_TOKEN_SETS,
    expand_header,
    get_normalized_header,
    match_header,
    normalize_header,
    score_header_vs_field,
    validate_token_sets_vs_schema,
)
from schema_loader import load_schema

SCHEMA_PATH = Path(__file__).parent.parent / "canonical_schema.yaml"


# ── Schema coverage ───────────────────────────────────────────────────────────

def test_token_sets_cover_all_schema_fields():
    schema = load_schema(SCHEMA_PATH)
    warnings = validate_token_sets_vs_schema(schema.field_names)
    assert not warnings, f"Missing token sets for: {warnings}"


# ── normalize_header ──────────────────────────────────────────────────────────

class TestNormalizeHeader:
    def test_lowercase(self):
        assert normalize_header("CUSIP") == "cusip"

    def test_underscores_become_spaces(self):
        assert normalize_header("loanx_id") == "loanx id"

    def test_punctuation_stripped(self):
        assert normalize_header("Cpn. Sprd") == "cpn sprd"

    def test_multiple_spaces_collapsed(self):
        assert normalize_header("Coupon  Spread") == "coupon spread"

    def test_mixed_separators(self):
        assert normalize_header("CPN_SPRD") == "cpn sprd"

    def test_trailing_whitespace(self):
        assert normalize_header("  maturity  ") == "maturity"


# ── expand_header ─────────────────────────────────────────────────────────────

class TestExpandHeader:
    def test_cpn_expands_to_coupon(self):
        expanded, notes = expand_header("cpn")
        assert expanded == "coupon"
        assert any("cpn" in n for n in notes)

    def test_sprd_expands_to_spread(self):
        expanded, _ = expand_header("sprd")
        assert expanded == "spread"

    def test_multiple_tokens(self):
        expanded, _ = expand_header("cpn sprd")
        assert "coupon" in expanded
        assert "spread" in expanded

    def test_unknown_token_unchanged(self):
        expanded, _ = expand_header("cusip")
        assert expanded == "cusip"

    def test_mdy_expands_to_moodys(self):
        expanded, _ = expand_header("mdy rtg")
        assert "moodys" in expanded
        assert "rating" in expanded

    def test_ccy_expands_to_currency(self):
        expanded, _ = expand_header("ccy")
        assert "currency" in expanded

    def test_px_expands_to_price(self):
        expanded, _ = expand_header("px")
        assert "price" in expanded

    def test_mat_expands_to_maturity(self):
        expanded, _ = expand_header("mat dt")
        assert "maturity" in expanded
        assert "date" in expanded

    def test_lx_expands_to_loanx(self):
        expanded, _ = expand_header("lx id")
        assert "loanx" in expanded

    def test_sofr_stays_sofr(self):
        expanded, _ = expand_header("sofr spread")
        assert "sofr" in expanded


# ── score_header_vs_field ─────────────────────────────────────────────────────

class TestScoreHeaderVsField:
    def test_cusip_exact_match(self):
        r = score_header_vs_field("CUSIP", "cusip", CANONICAL_TOKEN_SETS["cusip"])
        assert r.score > 0.7

    def test_isin_exact_match(self):
        r = score_header_vs_field("ISIN", "isin", CANONICAL_TOKEN_SETS["isin"])
        assert r.score > 0.7

    def test_cpn_sprd_has_partial_spread_match(self):
        # "Cpn Sprd" expands to "coupon spread"; "coupon" not in spread_bps token set
        # so Jaccard is low — a genuinely ambiguous header, score > 0.3 is expected
        r = score_header_vs_field("Cpn. Sprd", "spread_bps", CANONICAL_TOKEN_SETS["spread_bps"])
        assert r.score > 0.3, f"Expected partial match, got {r.score}"

    def test_cpn_sprd_reason_mentions_expansion(self):
        r = score_header_vs_field("Cpn Sprd", "spread_bps", CANONICAL_TOKEN_SETS["spread_bps"])
        assert "expanded" in r.reason or "matched" in r.reason

    def test_loanx_id_variants(self):
        for header in ["Loan ID", "LoanX ID", "LX ID", "Lin ID", "Facility ID"]:
            r = score_header_vs_field(header, "loanx_id", CANONICAL_TOKEN_SETS["loanx_id"])
            assert r.score > 0.2, f"'{header}' should score > 0.2 vs loanx_id, got {r.score}"

    def test_maturity_typo(self):
        r = score_header_vs_field("Matruity Date", "maturity_date",
                                  CANONICAL_TOKEN_SETS["maturity_date"])
        assert r.score > 0.4, f"Typo 'Matruity' should partially match, got {r.score}"

    def test_moodys_abbreviation(self):
        r = score_header_vs_field("Mdy Rtg", "moodys_rating",
                                  CANONICAL_TOKEN_SETS["moodys_rating"])
        assert r.score > 0.4

    def test_all_in_rate(self):
        # "All-In Rate" is genuinely ambiguous between coupon_rate and spread_bps;
        # a score in the 0.25-0.35 range is correct (not a strong match)
        r = score_header_vs_field("All-In Rate (%)", "coupon_rate",
                                  CANONICAL_TOKEN_SETS["coupon_rate"])
        assert r.score >= 0.25

    def test_sofr_floor_matches_floor_bps(self):
        r = score_header_vs_field("SOFR Floor (bps)", "floor_bps",
                                  CANONICAL_TOKEN_SETS["floor_bps"])
        assert r.score > 0.3

    def test_unrelated_header_low_score(self):
        r = score_header_vs_field("CUSIP", "par_amount", CANONICAL_TOKEN_SETS["par_amount"])
        assert r.score < 0.4

    def test_lien_type_variants(self):
        for header in ["Lien Type", "Seniority", "Lien Priority", "First Lien"]:
            r = score_header_vs_field(header, "lien_type", CANONICAL_TOKEN_SETS["lien_type"])
            assert r.score > 0.2, f"'{header}' vs lien_type got {r.score}"

    def test_issuer_variants(self):
        for header in ["Borrower", "Obligor Name", "Issuer", "Company Name"]:
            r = score_header_vs_field(header, "issuer_name",
                                      CANONICAL_TOKEN_SETS["issuer_name"])
            assert r.score > 0.2, f"'{header}' vs issuer_name got {r.score}"

    def test_base_rate_index_variants(self):
        for header in ["Base Rate", "Floating Index", "SOFR Index", "Reference Rate"]:
            r = score_header_vs_field(header, "base_rate_index",
                                      CANONICAL_TOKEN_SETS["base_rate_index"])
            assert r.score > 0.2, f"'{header}' vs base_rate_index got {r.score}"

    def test_moodys_industry_variants(self):
        for header in ["Industry", "Sector", "Moody's Industry"]:
            r = score_header_vs_field(header, "moodys_industry",
                                      CANONICAL_TOKEN_SETS["moodys_industry"])
            assert r.score > 0.2, f"'{header}' vs moodys_industry got {r.score}"

    def test_country_variants(self):
        for header in ["Country", "Jurisdiction", "Domicile"]:
            r = score_header_vs_field(header, "country", CANONICAL_TOKEN_SETS["country"])
            assert r.score > 0.2


# ── match_header (full ranking) ───────────────────────────────────────────────

class TestMatchHeader:
    def test_cusip_top_ranked(self):
        results = match_header("CUSIP")
        assert results[0].canonical_field == "cusip"

    def test_isin_top_ranked(self):
        results = match_header("ISIN")
        assert results[0].canonical_field == "isin"

    def test_spread_bps_variant(self):
        results = match_header("Sprd (bps)")
        top_fields = [r.canonical_field for r in results[:3]]
        assert "spread_bps" in top_fields, f"Expected spread_bps in top 3, got {top_fields}"

    def test_maturity_date_ranked(self):
        results = match_header("Maturity Date")
        top_fields = [r.canonical_field for r in results[:2]]
        assert "maturity_date" in top_fields

    def test_abbreviation_only_cpn_sprd(self):
        """'Cpn Sprd' should surface spread_bps or coupon_rate in top 3."""
        results = match_header("Cpn Sprd")
        top_fields = [r.canonical_field for r in results[:3]]
        assert "spread_bps" in top_fields or "coupon_rate" in top_fields, \
            f"Expected spread or coupon field in top 3, got {top_fields}"

    def test_typo_matruity(self):
        results = match_header("Matruity")
        top_fields = [r.canonical_field for r in results[:3]]
        assert "maturity_date" in top_fields, \
            f"Typo 'Matruity' -> expected maturity_date in top 3, got {top_fields}"

    def test_par_amount_variants(self):
        for header in ["Outstanding Balance", "Face Amount", "Notional", "Par Value"]:
            results = match_header(header)
            top_fields = [r.canonical_field for r in results[:3]]
            assert "par_amount" in top_fields, \
                f"'{header}' -> expected par_amount in top 3, got {top_fields}"

    def test_moodys_rtg(self):
        results = match_header("Mdy Rtg")
        top_fields = [r.canonical_field for r in results[:3]]
        assert "moodys_rating" in top_fields, \
            f"'Mdy Rtg' -> expected moodys_rating in top 3, got {top_fields}"

    def test_sp_rating(self):
        results = match_header("S&P Rating")
        top_fields = [r.canonical_field for r in results[:3]]
        assert "sp_rating" in top_fields

    def test_loanx_id_variants(self):
        for header in ["Loan ID", "LoanX ID", "Facility ID"]:
            results = match_header(header)
            top_fields = [r.canonical_field for r in results[:3]]
            assert "loanx_id" in top_fields, \
                f"'{header}' -> expected loanx_id in top 3, got {top_fields}"

    def test_results_sorted_descending(self):
        results = match_header("CUSIP")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_n_respected(self):
        assert len(match_header("CUSIP", top_n=3)) <= 3

    def test_get_normalized_header_cpn_sprd(self):
        norm = get_normalized_header("Cpn. Sprd")
        assert "coupon" in norm and "spread" in norm

    def test_get_normalized_header_lx_id(self):
        norm = get_normalized_header("LX ID")
        assert "loanx" in norm
