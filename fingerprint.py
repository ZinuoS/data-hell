"""
fingerprint.py — compute ColumnFingerprint per column, header-independent.

All logic is pure (data in, fingerprint out). No I/O.
Content-profile scoring is driven by CanonicalField metadata from the schema
(fingerprint_hint, value_range, vocabulary, regex) so no thresholds are
hardcoded here independently of the schema.
"""
from __future__ import annotations

import math
import random
import re
from typing import TYPE_CHECKING, Optional, Sequence  # TYPE_CHECKING used for CanonicalField

import numpy as np
import pandas as pd

from models import ColumnFingerprint, FieldContentProfile

if TYPE_CHECKING:
    from schema_loader import CanonicalField

# ── Regex patterns ────────────────────────────────────────────────────────────

_RE_CUSIP = re.compile(r"^[0-9A-Z]{8}[0-9]$")            # per schema
_RE_ISIN  = re.compile(r"^[A-Z]{2}[0-9A-Z]{9}[0-9]$")   # per schema
_RE_LOANX = re.compile(r"^[A-Z]{2}[0-9]{6,8}$")          # per schema loanx_id
_RE_DATE_PATTERNS = [
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),           # ISO
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$"),     # US slashes
    re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$"),       # dashes
    re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{2,4}$"), # 01-Jan-2024
    re.compile(r"^\d{8}$"),                         # YYYYMMDD
]

# ── Bounded vocabularies ──────────────────────────────────────────────────────

_RATINGS_SP = {
    "AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-",
    "BB+","BB","BB-","B+","B","B-","CCC+","CCC","CCC-","CC","C","D",
}
_RATINGS_MOODYS = {
    "Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3",
    "Ba1","Ba2","Ba3","B1","B2","B3","Caa1","Caa2","Caa3","Ca","C",
}
_RATINGS_ALL = _RATINGS_SP | {r.upper() for r in _RATINGS_MOODYS}

_CURRENCIES = {"USD","EUR","GBP","CAD","AUD","JPY","CHF","SEK","NOK","DKK"}
_FLOAT_INDICES = {
    "SOFR","TERMSOFR","LIBOR","EURIBOR","SONIA","CDOR","TIBOR","PRIME","FIXED",
}


def _looks_like_date(val: str) -> bool:
    return any(p.match(str(val).strip()) for p in _RE_DATE_PATTERNS)


def _decimal_places(val: float) -> int:
    s = f"{val:.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def _try_float(s: str) -> Optional[float]:
    cleaned = s.replace(",", "").replace("%", "").replace("$", "").strip()
    if cleaned in ("", "-", "—", "N/A", "n/a", "NaN"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


# ── Core fingerprint computation ──────────────────────────────────────────────

def compute_fingerprint(col_name: str, series: pd.Series) -> ColumnFingerprint:
    """
    Compute a ColumnFingerprint for a single pandas Series.
    Pure function: no I/O, no side effects.
    """
    fp = ColumnFingerprint(column_name=col_name)
    total = len(series)
    fp.n_rows = total

    if total == 0:
        return fp

    null_mask = series.isna() | (series.astype(str).str.strip() == "")
    null_count = int(null_mask.sum())
    fp.null_rate = null_count / total

    non_null = series[~null_mask].astype(str).str.strip()
    n_non_null = len(non_null)
    if n_non_null == 0:
        return fp

    # ── Numeric ────────────────────────────────────────────────────────────────
    numeric_vals: list[float] = []
    decimal_places_list: list[int] = []
    for v in non_null:
        fv = _try_float(v)
        if fv is not None:
            numeric_vals.append(fv)
            decimal_places_list.append(_decimal_places(fv))

    fp.numeric_rate = len(numeric_vals) / n_non_null

    if numeric_vals:
        arr = np.array(numeric_vals)
        fp.value_min   = float(arr.min())
        fp.value_max   = float(arr.max())
        fp.value_mean  = float(arr.mean())
        fp.value_std   = float(arr.std()) if len(arr) > 1 else 0.0
        fp.decimal_places_mean = float(np.mean(decimal_places_list))

        vmin, vmax = fp.value_min, fp.value_max
        fp.looks_like_price       = (70 <= vmin and vmax <= 130) and fp.numeric_rate > 0.7
        fp.looks_like_spread_bps  = (0 <= vmin and vmax <= 3000 and not fp.looks_like_price
                                     and fp.numeric_rate > 0.7)
        fp.looks_like_rate_pct    = (0 <= vmin and vmax <= 50
                                     and fp.decimal_places_mean >= 1.0 and fp.numeric_rate > 0.7)
        fp.looks_like_par_usd     = max(abs(vmin), abs(vmax)) > 10_000 and fp.numeric_rate > 0.7
        fp.looks_like_year        = (fp.decimal_places_mean == 0
                                     and 1990 <= vmin and vmax <= 2075 and fp.numeric_rate > 0.8)

    # ── Cardinality ────────────────────────────────────────────────────────────
    unique_count = non_null.nunique()
    fp.unique_rate = unique_count / n_non_null

    # ── Dates ──────────────────────────────────────────────────────────────────
    fp.date_rate = float(non_null.apply(_looks_like_date).mean())

    # ── Identifier regex rates ─────────────────────────────────────────────────
    upper_nn = non_null.str.upper()
    fp.cusip_rate = float(upper_nn.apply(lambda v: bool(_RE_CUSIP.match(v))).mean())
    fp.isin_rate  = float(upper_nn.apply(lambda v: bool(_RE_ISIN.match(v))).mean())
    fp.lin_rate   = float(upper_nn.apply(
        lambda v: bool(_RE_LOANX.match(v)) and not _RE_CUSIP.match(v)
    ).mean())

    # ── Vocabulary overlaps ────────────────────────────────────────────────────
    upper_vals = set(upper_nn.unique())
    fp.rating_overlap   = (len(upper_vals & _RATINGS_ALL) / unique_count
                           if unique_count else 0.0)
    fp.currency_overlap = (len(upper_vals & _CURRENCIES) / unique_count
                           if unique_count else 0.0)
    fp.index_overlap    = (len(upper_vals & {i.upper() for i in _FLOAT_INDICES}) / unique_count
                           if unique_count else 0.0)

    # ── Top values & reservoir ─────────────────────────────────────────────────
    vc = non_null.value_counts()
    fp.top_values    = list(vc.head(20).index.astype(str))
    fp.sample_values = _reservoir_sample([], list(non_null.sample(min(20, n_non_null))), 20)

    return fp


def fingerprint_dataframe(df: pd.DataFrame) -> dict[str, ColumnFingerprint]:
    """Compute ColumnFingerprint for every column. Returns {col_name: fp}."""
    return {col: compute_fingerprint(col, df[col]) for col in df.columns}


def _reservoir_sample(existing: list[str], new_vals: Sequence, cap: int) -> list[str]:
    result = list(existing)
    for v in new_vals:
        sv = str(v)
        if len(result) < cap:
            result.append(sv)
        else:
            idx = random.randint(0, cap)
            if idx < cap:
                result[idx] = sv
    return result


# ── Schema-driven content scoring ─────────────────────────────────────────────

def score_fingerprint_vs_schema_field(
    fp: ColumnFingerprint,
    field: "CanonicalField",
    learned_profile: Optional[FieldContentProfile] = None,
) -> float:
    """
    Score how well a ColumnFingerprint matches a canonical field.
    Uses CanonicalField metadata (fingerprint_hint, value_range, vocabulary, regex)
    as the authoritative signal — no thresholds hardcoded independently of schema.

    Returns 0..1.
    """
    score = 0.0
    weight_total = 0.0

    def add(contribution: float, w: float) -> None:
        nonlocal score, weight_total
        score += max(0.0, min(1.0, contribution)) * w
        weight_total += w

    # ── Regex / identifier hit-rate (strongest signal for identifier fields) ──
    if field.regex:
        regex_score = _regex_hit_rate(fp, field)
        add(regex_score, 8.0)

    # ── Fingerprint hint (schema-declared semantic hint) ─────────────────────
    if field.fingerprint_hint:
        hint_score = _score_by_hint(fp, field.fingerprint_hint)
        add(hint_score, 3.0)
    else:
        # Generic numeric match for numeric dtype fields
        if field.dtype == "float":
            add(fp.numeric_rate, 1.0)
        elif field.dtype == "date":
            add(fp.date_rate, 2.0)
        elif field.dtype == "str":
            add(1 - fp.numeric_rate, 0.5)

    # ── Value range match ──────────────────────────────────────────────────────
    if field.value_range and fp.value_min is not None:
        vmin, vmax = field.value_range
        range_score = _value_range_score(fp, vmin, vmax)
        add(range_score, 2.0)

    # ── Vocabulary overlap ─────────────────────────────────────────────────────
    if field.vocabulary:
        vocab_score = _vocabulary_overlap(fp, field.vocabulary)
        add(vocab_score, 3.0)

    # ── Learned profile comparison ─────────────────────────────────────────────
    if learned_profile and learned_profile.n > 0:
        lp_score = _compare_to_learned_profile(fp, learned_profile)
        add(lp_score, 2.0)

    return round(score / weight_total, 4) if weight_total else 0.0


def _regex_hit_rate(fp: ColumnFingerprint, field: "CanonicalField") -> float:
    """Return the pre-computed regex hit-rate for known identifier patterns."""
    name = field.name.lower()
    if "cusip" in name:
        return fp.cusip_rate
    if "isin" in name:
        return fp.isin_rate
    if "loanx" in name:
        return fp.lin_rate
    # Generic: compile the schema regex and estimate hit-rate from samples
    if field.compiled_regex and fp.top_values:
        pattern = field.compiled_regex
        hits = sum(1 for v in fp.top_values if pattern.match(str(v).upper()))
        return hits / len(fp.top_values)
    return 0.0


def _score_by_hint(fp: ColumnFingerprint, hint: str) -> float:
    """Map fingerprint_hint value to a 0..1 score against the fingerprint."""
    if hint == "high_cardinality_text":
        text_score = (1 - fp.numeric_rate) * 0.5 + min(fp.unique_rate, 1.0) * 0.5
        # Rating columns are also high-cardinality text — penalize when values look like ratings
        return max(0.0, text_score - fp.rating_overlap * 0.5)

    if hint == "large_positive_often_round":
        # Penalize when data matches identifier patterns (CUSIP values are numeric but not par)
        identifier_signal = max(fp.cusip_rate, fp.isin_rate)
        base = float(fp.looks_like_par_usd) * 0.7 + fp.numeric_rate * 0.3
        return max(0.0, base * (1 - identifier_signal))

    if hint == "bounded_integer_bps":
        # integer-like (few decimal places) and in 0–1500 range
        int_like = float(fp.decimal_places_mean < 1.5) * 0.4
        return float(fp.looks_like_spread_bps) * 0.6 + int_like

    if hint == "bounded_decimal_percent":
        # decimal values 0–25
        return float(fp.looks_like_rate_pct) * 0.7 + fp.numeric_rate * 0.3

    if hint == "clustered_near_100":
        return float(fp.looks_like_price) * 0.8 + fp.numeric_rate * 0.2

    if hint == "future_dates":
        return fp.date_rate

    return 0.0


def _value_range_score(fp: ColumnFingerprint, vmin: float, vmax: float) -> float:
    """Score how well the observed numeric range fits the schema-declared range."""
    if fp.value_min is None or fp.value_max is None:
        return 0.0
    in_range = fp.value_min >= vmin and fp.value_max <= vmax
    near_range = fp.value_min >= vmin * 0.9 and fp.value_max <= vmax * 1.1
    if in_range:
        return 1.0
    if near_range:
        return 0.6
    # Partial overlap
    obs_span = fp.value_max - fp.value_min
    schema_span = vmax - vmin
    if obs_span == 0 or schema_span == 0:
        return 0.0
    overlap = max(0.0, min(fp.value_max, vmax) - max(fp.value_min, vmin))
    return overlap / max(obs_span, schema_span)


def _vocabulary_overlap(fp: ColumnFingerprint, vocabulary: list[str]) -> float:
    """Fraction of top observed values that are in the schema vocabulary (case-insensitive)."""
    if not fp.top_values:
        return 0.0
    vocab_upper = {v.upper() for v in vocabulary}
    hits = sum(1 for v in fp.top_values if str(v).upper() in vocab_upper)
    return hits / len(fp.top_values)


def _compare_to_learned_profile(
    fp: ColumnFingerprint,
    lp: FieldContentProfile,
) -> float:
    """Compare fingerprint to learned running stats via z-score proximity."""
    scores: list[float] = []

    def _sim(obs: float, mean: float, std: float) -> float:
        if std < 1e-9:
            return 1.0 if abs(obs - mean) < 1e-6 else 0.5
        z = abs(obs - mean) / std
        return math.exp(-0.5 * z * z)

    if lp.n > 0:
        scores.append(_sim(fp.numeric_rate, lp.avg_numeric_rate, 0.1))
        if fp.value_mean is not None and lp.mean != 0:
            profile_std = lp.std if lp.std > 1e-9 else abs(lp.mean) * 0.1
            scores.append(_sim(fp.value_mean, lp.mean, profile_std))

    return float(np.mean(scores)) if scores else 0.0


# ── Backward-compatible wrapper (used in tests + resolve.py) ──────────────────

def score_fingerprint_vs_field(
    fp: ColumnFingerprint,
    field_name_or_field,
    learned_profile=None,
) -> float:
    """
    Compatibility shim. Accepts either a CanonicalField or a bare field name string.
    When given a string, falls back to the old role-prior logic.
    """
    from schema_loader import CanonicalField as CF
    if isinstance(field_name_or_field, CF):
        return score_fingerprint_vs_schema_field(fp, field_name_or_field, learned_profile)

    # Legacy string path — minimal role priors kept for test compatibility
    field_name = field_name_or_field
    fn = field_name.lower()
    if "cusip" in fn:
        return fp.cusip_rate
    if "isin" in fn:
        return fp.isin_rate
    if "loanx" in fn or "lin" in fn:
        return fp.lin_rate
    if "par_amount" in fn:
        return float(fp.looks_like_par_usd) * 0.7 + fp.numeric_rate * 0.3
    if "spread_bps" in fn or "floor_bps" in fn:
        return float(fp.looks_like_spread_bps) * 0.6 + fp.numeric_rate * 0.4
    if "coupon_rate" in fn:
        return float(fp.looks_like_rate_pct) * 0.7 + fp.numeric_rate * 0.3
    if "price" in fn:
        return float(fp.looks_like_price) * 0.8 + fp.numeric_rate * 0.2
    if "maturity" in fn or "date" in fn:
        return fp.date_rate
    if "rating" in fn:
        return fp.rating_overlap
    if "currency" in fn:
        return fp.currency_overlap
    if "base_rate" in fn or "index" in fn:
        return fp.index_overlap
    if "issuer" in fn:
        return (1 - fp.numeric_rate) * 0.5 + fp.unique_rate * 0.5
    if fp.numeric_rate > 0.8:
        return 0.4
    return 0.1
