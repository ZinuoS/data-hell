"""
nlp_match.py — deterministic lightweight header matcher. No LLM, no trained models.

Pipeline per header:
  1. NORMALIZE  — lowercase, strip punctuation, collapse whitespace
  2. EXPAND     — finance token abbreviation map (finite, hand-maintained)
  3. TOKENIZE   — split into token set
  4. SCORE      — set-overlap + rapidfuzz edit-distance / token-sort ratio
  5. RETURN     — ranked list of (canonical_field, score, reason)

CANONICAL_TOKEN_SETS keys must exactly match the canonical_schema.yaml field names.
A startup check will fail loudly if the schema adds a field not covered here.
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rapidfuzz import fuzz

# ── Finance abbreviation / synonym token map ──────────────────────────────────
# TOKEN map of FINITE finance stems — does NOT grow with managers.
# All lowercase. Keeps the vocabulary inspectable and auditable.

FINANCE_TOKEN_MAP: dict[str, str] = {
    # Spread / rate
    "sprd":    "spread",
    "spd":     "spread",
    "spr":     "spread",
    "cpn":     "coupon",
    "coupon":  "coupon",
    "rtg":     "rating",
    "rtgs":    "rating",
    "mdy":     "moodys",
    "mdys":    "moodys",
    "s&p":     "sp",
    "sandp":   "sp",
    "amt":     "amount",
    "amnt":    "amount",
    "bal":     "balance",
    "px":      "price",
    "prc":     "price",
    "pric":    "price",
    "mat":     "maturity",
    "matu":    "maturity",
    "mty":     "maturity",
    "orig":    "origination",
    "org":     "origination",
    "oblig":   "obligor",
    "oblg":    "obligor",
    "borr":    "borrower",
    "borrow":  "borrower",
    "issuer":  "issuer",
    "par":     "par",
    "face":    "par",
    "notl":    "notional",
    "notional":"notional",
    "commit":  "commitment",
    "cmmt":    "commitment",
    "fac":     "facility",
    "facil":   "facility",
    "id":      "id",
    "ident":   "identifier",
    "num":     "number",
    "no":      "number",
    "nr":      "number",
    "curr":    "currency",
    "ccy":     "currency",
    "fx":      "currency",
    "lien":    "lien",
    "snr":     "senior",
    "sr":      "senior",
    "jnr":     "junior",
    "jr":      "junior",
    "sec":     "secured",
    "unsec":   "unsecured",
    "fl":      "floor",
    "flr":     "floor",
    "sofr":    "sofr",
    "libor":   "libor",
    "euribor": "euribor",
    "sonia":   "sonia",
    "ind":     "index",
    "idx":     "index",
    "bps":     "bps",
    "bp":      "bps",
    "pct":     "percent",
    "%":       "percent",
    "yr":      "year",
    "yrs":     "year",
    "dt":      "date",
    "dte":     "date",
    "inds":    "industry",
    "sect":    "sector",
    "type":    "type",
    "tp":      "type",
    "cls":     "class",
    "1l":      "firstlien",
    "2l":      "secondlien",
    "1st":     "first",
    "2nd":     "second",
    "ln":      "loan",
    "lns":     "loan",
    "lx":      "loanx",
    "lin":     "loanx",
    "ai":      "allin",
    "allin":   "allin",
    "all-in":  "allin",
    "ttm":     "timetomaturity",
    "cntry":   "country",
    "cty":     "country",
    "ctry":    "country",
    "domicile":"country",
    "jur":     "jurisdiction",
    "marg":    "margin",
    "mrg":     "margin",
    "base":    "base",
    "ref":     "reference",
    "index":   "index",
    "flr":     "floor",
    "fl":      "floor",
    "pr":      "price",
    "mkt":     "market",
    "prin":    "principal",
    "princ":   "principal",
    "notl":    "notional",
}

# ── Canonical field token sets ────────────────────────────────────────────────
# Keys MUST match field names in canonical_schema.yaml exactly.
# A startup validation check compares these keys to the loaded schema.

CANONICAL_TOKEN_SETS: dict[str, frozenset[str]] = {
    "issuer_name":     frozenset(["issuer", "borrower", "obligor", "name", "company"]),
    "cusip":           frozenset(["cusip"]),
    "isin":            frozenset(["isin"]),
    "loanx_id":        frozenset(["loanx", "loan", "lin", "id", "identifier",
                                  "facility", "lx", "number"]),
    "par_amount":      frozenset(["par", "face", "notional", "outstanding",
                                  "balance", "amount", "principal", "size"]),
    "spread_bps":      frozenset(["spread", "bps", "margin", "coupon",
                                  "overfloating", "overindex"]),
    "base_rate_index": frozenset(["base", "rate", "index", "sofr", "libor",
                                  "euribor", "floating", "reference"]),
    "coupon_rate":     frozenset(["coupon", "rate", "allin", "interest",
                                  "allinrate", "percent"]),
    "floor_bps":       frozenset(["floor", "bps", "minimum", "sofr", "libor"]),
    "price":           frozenset(["price", "bid", "mark", "dollar", "mid",
                                  "clean", "dirty", "px", "market"]),
    "maturity_date":   frozenset(["maturity", "date", "final", "legal",
                                  "expiry", "matures", "due"]),
    "moodys_rating":   frozenset(["moodys", "moody", "mdy", "rating",
                                  "credit", "grade"]),
    "sp_rating":       frozenset(["sp", "sandp", "rating", "credit", "grade"]),
    "moodys_industry": frozenset(["industry", "sector", "moodys", "segment",
                                  "classification", "gics", "sic"]),
    "currency":        frozenset(["currency", "ccy", "denomination", "fx",
                                  "curr", "iso4217"]),
    "country":         frozenset(["country", "jurisdiction", "domicile",
                                  "nation", "iso3166", "iso"]),
    "lien_type":       frozenset(["lien", "type", "seniority", "senior",
                                  "junior", "first", "second", "priority",
                                  "position", "rank"]),
}


def validate_token_sets_vs_schema(schema_field_names: list[str]) -> list[str]:
    """
    Check that CANONICAL_TOKEN_SETS covers every field in the schema.
    Returns a list of warning strings (empty = all clear).
    Called once at startup by pipeline.py.
    """
    warnings: list[str] = []
    covered = set(CANONICAL_TOKEN_SETS.keys())
    for name in schema_field_names:
        if name not in covered:
            warnings.append(
                f"[nlp_match] No token set for schema field '{name}'. "
                f"NLP matching will fall back to field-name split only. "
                f"Add an entry to CANONICAL_TOKEN_SETS in nlp_match.py."
            )
    return warnings


def _fallback_token_set(field_name: str) -> frozenset[str]:
    """Generate a minimal token set by splitting the field name on underscores."""
    return frozenset(p for p in field_name.split("_") if len(p) > 1)


# ── Normalization ─────────────────────────────────────────────────────────────

def normalize_header(raw: str) -> str:
    """Lowercase, replace separators with spaces, collapse whitespace."""
    s = raw.strip().lower()
    s = re.sub(r"[_\-/\\|,\.]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def expand_header(normalized: str) -> tuple[str, list[str]]:
    """Token-by-token expansion via FINANCE_TOKEN_MAP. Returns (expanded, notes)."""
    tokens = normalized.split()
    expanded: list[str] = []
    notes: list[str] = []
    for tok in tokens:
        if tok in FINANCE_TOKEN_MAP:
            exp = FINANCE_TOKEN_MAP[tok]
            if exp != tok:
                notes.append(f"'{tok}'->'{exp}'")
            expanded.append(exp)
        else:
            expanded.append(tok)
    return " ".join(expanded), notes


def tokenize(expanded: str) -> frozenset[str]:
    """Split expanded header into an order-independent token set."""
    return frozenset(t for t in expanded.split() if t)


# ── Scoring ────────────────────────────────────────────────────────────────────

@dataclass
class NLPMatchResult:
    canonical_field: str
    score: float
    reason: str
    token_overlap_score: float = 0.0
    fuzzy_score: float = 0.0
    expansions: list[str] = field(default_factory=list)


def score_header_vs_field(
    raw_header: str,
    canonical_field: str,
    field_tokens: frozenset[str],
) -> NLPMatchResult:
    """Score a single (raw_header, canonical_field) pair. Pure function."""
    normalized = normalize_header(raw_header)
    expanded, expansions = expand_header(normalized)
    header_tokens = tokenize(expanded)

    if not field_tokens or not header_tokens:
        token_overlap = 0.0
    else:
        intersection = header_tokens & field_tokens
        union        = header_tokens | field_tokens
        token_overlap = len(intersection) / len(union)

    fuzzy_raw   = fuzz.token_sort_ratio(expanded, " ".join(sorted(field_tokens))) / 100.0
    fuzzy_fname = fuzz.partial_ratio(expanded, canonical_field.replace("_", " ")) / 100.0
    fuzzy = max(fuzzy_raw, fuzzy_fname)

    combined = 0.6 * token_overlap + 0.4 * fuzzy

    parts: list[str] = []
    if expansions:
        parts.append("expanded " + ", ".join(expansions))
    if header_tokens & field_tokens:
        parts.append(f"matched tokens {sorted(header_tokens & field_tokens)}")
    if fuzzy > 0.7 and token_overlap < 0.3:
        parts.append(f"fuzzy match {fuzzy:.2f}")
    reason = "; ".join(parts) if parts else "no strong match"

    return NLPMatchResult(
        canonical_field=canonical_field,
        score=round(combined, 4),
        reason=reason,
        token_overlap_score=round(token_overlap, 4),
        fuzzy_score=round(fuzzy, 4),
        expansions=expansions,
    )


def match_header(
    raw_header: str,
    canonical_fields: Optional[list[str]] = None,
    top_n: int = 3,
) -> list[NLPMatchResult]:
    """
    Score a raw header against all (or specified) canonical fields.
    Returns results sorted by descending score, capped at top_n.
    """
    if canonical_fields is None:
        canonical_fields = list(CANONICAL_TOKEN_SETS.keys())

    results = [
        score_header_vs_field(
            raw_header, cf,
            CANONICAL_TOKEN_SETS.get(cf) or _fallback_token_set(cf)
        )
        for cf in canonical_fields
    ]
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_n]


def get_normalized_header(raw: str) -> str:
    """Full normalize+expand pipeline to the lookup key used in the stores."""
    normalized = normalize_header(raw)
    expanded, _ = expand_header(normalized)
    return expanded
