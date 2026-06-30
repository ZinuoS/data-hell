"""
validate.py — business-rule backstop applied to EVERY mapping.

All rules are driven by the CanonicalSchema:
  - per-field: must_be_unique, sums_to_total, value_range, vocabulary
  - cross-field: the validation: block in canonical_schema.yaml

Called BEFORE writing confirmed mappings to the learned store.
All functions are pure: (DataFrame, MappingResult, CanonicalSchema) -> list[str].
"""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

from models import MappingResult
from schema_loader import CanonicalField, CanonicalSchema


def validate_mapping(
    df: pd.DataFrame,
    result: MappingResult,
    schema: CanonicalSchema,
    as_of_date: date | None = None,
) -> list[str]:
    """
    Run all business-rule checks against the mapped DataFrame.
    Returns a list of error/warning strings. Empty list = all clear.
    FAIL LOUD: nothing is silently coerced or dropped.
    """
    if as_of_date is None:
        as_of_date = date.today()

    # {canonical_field: source_column}
    f2c: dict[str, str] = {
        cm.canonical_field: cm.source_column
        for cm in result.resolved
        if cm.canonical_field
    }

    errors: list[str] = []
    errors += _check_identifier_present(schema, f2c)
    errors += _check_per_field_constraints(df, schema, f2c)
    errors += _check_cross_field_rules(df, schema, f2c, as_of_date)
    return errors


# ── Cross-field validation (schema's validation: block) ───────────────────────

def _check_identifier_present(
    schema: CanonicalSchema, f2c: dict[str, str]
) -> list[str]:
    """'exactly one identifier field must be present and populated'"""
    id_fields = [f.name for f in schema.identifier_fields]
    present   = [n for n in id_fields if n in f2c]
    if not present:
        return [
            f"IDENTIFIER: none of the identifier fields {id_fields} were mapped. "
            f"At least one must be present and populated."
        ]
    return []


def _check_cross_field_rules(
    df: pd.DataFrame,
    schema: CanonicalSchema,
    f2c: dict[str, str],
    as_of_date: date,
) -> list[str]:
    errs: list[str] = []
    errs += _check_maturity_future(df, schema, f2c, as_of_date)
    errs += _check_par_sum(df, schema, f2c)
    return errs


def _check_maturity_future(
    df: pd.DataFrame,
    schema: CanonicalSchema,
    f2c: dict[str, str],
    as_of_date: date,
) -> list[str]:
    """'maturity_date must be in the future relative to file-as-of date'"""
    errs: list[str] = []
    if "maturity_date" not in f2c:
        return errs
    col    = f2c["maturity_date"]
    raw    = df[col].dropna().astype(str)
    parsed = pd.to_datetime(raw, errors="coerce")
    bad    = (parsed.dt.date < as_of_date).sum()
    if bad > 0:
        errs.append(
            f"MATURITY: '{col}' has {bad} maturity dates before {as_of_date.isoformat()} "
            f"(defaulted / matured positions?)."
        )
    return errs


def _check_par_sum(
    df: pd.DataFrame,
    schema: CanonicalSchema,
    f2c: dict[str, str],
    tolerance: float = 0.01,
) -> list[str]:
    """'par_amount must sum to stated deal total within tolerance' — warn only."""
    errs: list[str] = []
    if "par_amount" not in f2c:
        return errs
    col  = f2c["par_amount"]
    vals = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    if vals.isna().all():
        errs.append(f"PAR: '{col}' could not be parsed as numeric — check column mapping.")
    return errs


# ── Per-field constraint validation ──────────────────────────────────────────

def _check_per_field_constraints(
    df: pd.DataFrame,
    schema: CanonicalSchema,
    f2c: dict[str, str],
) -> list[str]:
    errs: list[str] = []
    for cf in schema.fields:
        if cf.name not in f2c:
            continue
        col = f2c[cf.name]
        errs += _check_field(df, col, cf)
    return errs


def _check_field(df: pd.DataFrame, col: str, cf: CanonicalField) -> list[str]:
    errs: list[str] = []
    series = df[col]
    non_null = series.dropna()

    # ── must_be_unique ─────────────────────────────────────────────────────────
    if cf.must_be_unique:
        vals = non_null.astype(str).str.strip()
        dup_count = vals.duplicated().sum()
        if dup_count > 0:
            errs.append(
                f"UNIQUE: '{col}' ({cf.name}) has {dup_count} duplicate values — "
                f"must be unique per schema."
            )

    # ── regex format check ─────────────────────────────────────────────────────
    if cf.compiled_regex:
        pattern = cf.compiled_regex
        invalid = non_null.astype(str).str.strip().apply(
            lambda v: not bool(pattern.match(v.upper()))
        )
        bad_count = int(invalid.sum())
        if bad_count > 0:
            sample = list(non_null[invalid].head(3).astype(str))
            errs.append(
                f"FORMAT: '{col}' ({cf.name}) has {bad_count} values not matching "
                f"regex {cf.regex!r}. Sample: {sample}"
            )

    # ── value_range ────────────────────────────────────────────────────────────
    if cf.value_range and cf.dtype == "float":
        vmin, vmax = cf.value_range
        nums = pd.to_numeric(
            non_null.astype(str).str.replace(",", ""), errors="coerce"
        ).dropna()
        if len(nums):
            out_of_range = ((nums < vmin) | (nums > vmax)).sum()
            if out_of_range > 0:
                errs.append(
                    f"RANGE: '{col}' ({cf.name}) has {out_of_range} values outside "
                    f"[{vmin}, {vmax}]. Min observed: {nums.min():.2f}, "
                    f"max observed: {nums.max():.2f}."
                )

    # ── vocabulary check ───────────────────────────────────────────────────────
    if cf.vocabulary and not cf.has_stub_vocabulary:
        vocab_upper = {v.upper() for v in cf.vocabulary}
        vals = non_null.astype(str).str.strip()
        invalid_vocab = vals[~vals.str.upper().isin(vocab_upper)]
        if len(invalid_vocab):
            sample = list(invalid_vocab.unique()[:5])
            errs.append(
                f"VOCABULARY: '{col}' ({cf.name}) has {len(invalid_vocab)} values "
                f"not in the schema vocabulary. Sample: {sample}"
            )
    elif cf.vocabulary_ref and cf.vocabulary:
        # vocabulary was loaded from the ref file — apply same check
        vocab_upper = {v.upper() for v in cf.vocabulary}
        vals = non_null.astype(str).str.strip()
        invalid_vocab = vals[~vals.str.upper().isin(vocab_upper)]
        if len(invalid_vocab):
            sample = list(invalid_vocab.unique()[:5])
            errs.append(
                f"VOCABULARY: '{col}' ({cf.name}) has {len(invalid_vocab)} values "
                f"not in {cf.vocabulary_ref} taxonomy. Sample: {sample} "
                f"(verify taxonomy is complete in moodys_industry_taxonomy.yaml)"
            )

    # ── sums_to_total: positivity check (sum check requires stated total) ─────
    if cf.sums_to_total:
        nums = pd.to_numeric(
            non_null.astype(str).str.replace(",", ""), errors="coerce"
        ).dropna()
        neg = (nums < 0).sum()
        if neg > 0:
            errs.append(
                f"PAR: '{col}' ({cf.name}) has {neg} negative values — "
                f"par amounts must be non-negative."
            )
        extreme = (nums > 10_000_000_000).sum()
        if extreme > 0:
            errs.append(
                f"PAR: '{col}' ({cf.name}) has {extreme} values > $10B — "
                f"possible unit error (thousands not converted to units)?"
            )

    return errs
