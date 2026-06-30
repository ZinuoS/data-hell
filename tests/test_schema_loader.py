"""
Tests for schema_loader.py — the single source of truth for the canonical schema.

Verifies:
  - schema loads cleanly and prints the right field count
  - all field names are unique
  - all regexes compile
  - all vocabularies are non-empty (except the taxonomy stub)
  - value_ranges are well-formed
  - dynamic Pydantic row model is generated correctly
  - bad schemas are rejected loudly
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from schema_loader import (
    CanonicalField,
    CanonicalSchema,
    build_dynamic_row_model,
    load_schema,
)

SCHEMA_PATH = Path(__file__).parent.parent / "canonical_schema.yaml"

# Expected field names — if the schema changes these tests catch the drift
EXPECTED_FIELDS = [
    "issuer_name", "cusip", "isin", "loanx_id",
    "par_amount", "spread_bps", "base_rate_index", "coupon_rate",
    "floor_bps", "price", "maturity_date", "moodys_rating", "sp_rating",
    "moodys_industry", "currency", "country", "lien_type",
]


@pytest.fixture(scope="module")
def schema():
    return load_schema(SCHEMA_PATH)


# ── Schema loads correctly ────────────────────────────────────────────────────

class TestSchemaLoads:
    def test_field_count(self, schema):
        assert len(schema.fields) == len(EXPECTED_FIELDS), (
            f"Expected {len(EXPECTED_FIELDS)} fields, got {len(schema.fields)}. "
            f"Schema and EXPECTED_FIELDS in test are out of sync."
        )

    def test_field_names_match_expected(self, schema):
        actual = schema.field_names
        assert actual == EXPECTED_FIELDS, (
            f"Field name list mismatch.\n"
            f"  Expected: {EXPECTED_FIELDS}\n"
            f"  Actual:   {actual}"
        )

    def test_no_duplicate_field_names(self, schema):
        names = schema.field_names
        assert len(names) == len(set(names))

    def test_all_regexes_compile(self, schema):
        for field in schema.fields:
            if field.regex:
                try:
                    re.compile(field.regex)
                except re.error as e:
                    pytest.fail(f"Field '{field.name}' regex '{field.regex}' does not compile: {e}")

    def test_vocabularies_non_empty(self, schema):
        for field in schema.fields:
            if field.vocabulary is not None:
                assert len(field.vocabulary) > 0, \
                    f"Field '{field.name}' has an empty vocabulary list"

    def test_value_ranges_well_formed(self, schema):
        for field in schema.fields:
            if field.value_range is not None:
                assert len(field.value_range) == 2, \
                    f"Field '{field.name}' value_range must have 2 elements"
                assert field.value_range[0] <= field.value_range[1], \
                    f"Field '{field.name}' value_range[0] > value_range[1]"

    def test_dtypes_valid(self, schema):
        valid = {"str", "float", "date", "bool"}
        for field in schema.fields:
            assert field.dtype in valid, \
                f"Field '{field.name}' has unrecognized dtype '{field.dtype}'"

    def test_identifier_fields_present(self, schema):
        id_names = [f.name for f in schema.identifier_fields]
        assert "cusip"    in id_names
        assert "isin"     in id_names
        assert "loanx_id" in id_names

    def test_par_amount_sums_to_total(self, schema):
        par = schema.field_by_name("par_amount")
        assert par is not None
        assert par.sums_to_total is True

    def test_vocabulary_ref_stub_noted(self, schema):
        ind = schema.field_by_name("moodys_industry")
        assert ind is not None
        assert ind.vocabulary_ref == "moodys_industry_taxonomy"

    def test_fingerprint_hints_present(self, schema):
        hints = {f.name: f.fingerprint_hint for f in schema.fields if f.fingerprint_hint}
        assert "par_amount"  in hints
        assert "spread_bps"  in hints
        assert "price"       in hints
        assert "maturity_date" in hints
        assert "coupon_rate" in hints
        assert "issuer_name" in hints

    def test_spread_bps_value_range(self, schema):
        f = schema.field_by_name("spread_bps")
        assert f.value_range == [0, 1500]

    def test_price_value_range(self, schema):
        f = schema.field_by_name("price")
        assert f.value_range == [0, 105]


# ── CanonicalField model validation ──────────────────────────────────────────

class TestCanonicalFieldValidation:
    def test_bad_dtype_rejected(self):
        with pytest.raises(Exception):
            CanonicalField(name="x", dtype="integer", description="bad")

    def test_bad_regex_rejected(self):
        with pytest.raises(Exception):
            CanonicalField(name="x", dtype="str", description="bad", regex="[unclosed")

    def test_empty_vocabulary_rejected(self):
        with pytest.raises(Exception):
            CanonicalField(name="x", dtype="str", description="bad", vocabulary=[])

    def test_inverted_value_range_rejected(self):
        with pytest.raises(Exception):
            CanonicalField(name="x", dtype="float", description="bad",
                           value_range=[100, 0])

    def test_bad_fingerprint_hint_rejected(self):
        with pytest.raises(Exception):
            CanonicalField(name="x", dtype="float", description="bad",
                           fingerprint_hint="invented_hint")


# ── Duplicate field name detection ────────────────────────────────────────────

class TestCanonicalSchemaValidation:
    def test_duplicate_field_name_rejected(self):
        f = CanonicalField(name="cusip", dtype="str", description="dup")
        with pytest.raises(Exception):
            CanonicalSchema(fields=[f, f])

    def test_schema_with_all_fields_accepts(self, schema):
        # Re-parse to confirm Pydantic accepts the full loaded schema
        rebuilt = CanonicalSchema(fields=schema.fields,
                                  mappings=schema.mappings,
                                  validation=schema.validation)
        assert len(rebuilt.fields) == len(schema.fields)


# ── Dynamic row model ─────────────────────────────────────────────────────────

class TestDynamicRowModel:
    def test_model_has_all_fields(self, schema):
        Row = build_dynamic_row_model(schema)
        model_fields = set(Row.model_fields.keys())
        for name in schema.field_names:
            assert name in model_fields, f"Dynamic model missing field '{name}'"

    def test_model_instantiates_with_partial_data(self, schema):
        Row = build_dynamic_row_model(schema)
        row = Row(issuer_name="Acme Corp", par_amount=1_000_000.0, spread_bps=350.0)
        assert row.issuer_name == "Acme Corp"
        assert row.par_amount == 1_000_000.0
        assert row.cusip is None  # unset optional

    def test_model_field_count_matches_schema(self, schema):
        Row = build_dynamic_row_model(schema)
        assert len(Row.model_fields) == len(schema.fields)

    def test_schema_drift_detection(self, schema):
        """
        If someone adds a field to the schema but not the model, the dynamic
        model catches it because it's generated from the schema directly.
        Simulate by checking an added field would appear automatically.
        """
        Row = build_dynamic_row_model(schema)
        # All schema fields must be present — if schema grows, model grows
        assert set(Row.model_fields.keys()) == set(schema.field_names)
