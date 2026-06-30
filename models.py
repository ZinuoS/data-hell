"""
Shared Pydantic / dataclass models used across all pipeline modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Resolution confidence tiers ──────────────────────────────────────────────

class ConfidenceTier(str, Enum):
    HIGH   = "HIGH"    # >= 0.80 — emit directly
    MEDIUM = "MEDIUM"  # 0.50 – 0.79 — emit with warning in audit log
    LOW    = "LOW"     # < 0.50 — route to human review queue
    REVIEW = "REVIEW"  # explicitly flagged for human review regardless of score


class ResolutionMethod(str, Enum):
    MANUAL_OVERRIDE   = "manual_override"
    LEARNED_HEADER    = "learned_header"
    NLP_LEXICAL       = "nlp_lexical"
    CONTENT_FINGERPRINT = "content_fingerprint"
    COMBINED_HUNGARIAN = "combined_hungarian"
    UNRESOLVED        = "unresolved"


# ── Per-column fingerprint ────────────────────────────────────────────────────

@dataclass
class ColumnFingerprint:
    """Statistical + regex fingerprint of a single column's data. Header-independent."""
    column_name: str                     # raw header from source file
    null_rate: float = 0.0               # fraction of nulls
    numeric_rate: float = 0.0            # fraction parseable as float
    decimal_places_mean: float = 0.0     # mean decimal places (numeric rows only)
    unique_rate: float = 0.0             # cardinality / non-null count
    value_min: Optional[float] = None
    value_max: Optional[float] = None
    value_mean: Optional[float] = None
    value_std: Optional[float] = None
    # Regex hit rates (0..1) — CUSIP, ISIN, loan-id patterns
    cusip_rate: float = 0.0
    isin_rate: float = 0.0
    lin_rate: float = 0.0                # generic loan-id pattern
    # Bounded vocabulary overlap (0..1)
    rating_overlap: float = 0.0          # fraction matching rating vocabulary
    currency_overlap: float = 0.0
    index_overlap: float = 0.0           # SOFR / LIBOR / etc.
    # Value-range hints
    looks_like_price: bool = False       # values cluster 80–110
    looks_like_spread_bps: bool = False  # values cluster 0–2000
    looks_like_rate_pct: bool = False    # values cluster 0–30
    looks_like_par_usd: bool = False     # large absolute values (>1000)
    looks_like_year: bool = False        # 4-digit integers 1990–2060
    # Date detection
    date_rate: float = 0.0              # fraction parseable as a date
    # Vocabulary (for bounded fields)
    top_values: list[str] = field(default_factory=list)  # up to 20 most common values
    sample_values: list[str] = field(default_factory=list)  # reservoir sample (≤20)
    n_rows: int = 0


# ── Per-column resolution decision ───────────────────────────────────────────

@dataclass
class ColumnMapping:
    """The resolved mapping for one source column to one canonical field."""
    source_column: str
    normalized_header: str
    canonical_field: Optional[str]       # None if unresolved
    confidence: float                    # 0..1
    tier: ConfidenceTier
    method: ResolutionMethod
    reason: str                          # human-readable one-liner
    nlp_score: float = 0.0
    content_score: float = 0.0
    needs_review: bool = False


# ── File-level mapping result ─────────────────────────────────────────────────

@dataclass
class MappingResult:
    source_path: str
    resolved: list[ColumnMapping] = field(default_factory=list)
    review_queue: list[ColumnMapping] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    audit_log: list[dict] = field(default_factory=list)


# ── Learned store structures (JSON-serializable) ──────────────────────────────

class LearnedHeaderEntry(BaseModel):
    """Global header-index entry: normalized header -> canonical field with vote counts."""
    canonical_field: str
    vote_count: int = 1
    total_confidence: float = 0.0

    @property
    def mean_confidence(self) -> float:
        return self.total_confidence / self.vote_count if self.vote_count else 0.0


class FieldContentProfile(BaseModel):
    """Running statistical profile for a canonical field's content (Welford incremental)."""
    canonical_field: str
    n: int = 0                           # total rows seen
    mean: float = 0.0
    m2: float = 0.0                      # for Welford variance
    value_min: float = float("inf")
    value_max: float = float("-inf")
    numeric_rate_sum: float = 0.0
    null_rate_sum: float = 0.0
    cusip_rate_sum: float = 0.0
    isin_rate_sum: float = 0.0
    rating_overlap_sum: float = 0.0
    currency_overlap_sum: float = 0.0
    index_overlap_sum: float = 0.0
    date_rate_sum: float = 0.0
    # Reservoir sample of values (capped at 200)
    reservoir: list[str] = Field(default_factory=list)
    reservoir_cap: int = 200

    @property
    def variance(self) -> float:
        return self.m2 / self.n if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return self.variance ** 0.5

    @property
    def avg_numeric_rate(self) -> float:
        return self.numeric_rate_sum / self.n if self.n else 0.0

    @property
    def avg_null_rate(self) -> float:
        return self.null_rate_sum / self.n if self.n else 0.0

    @property
    def avg_cusip_rate(self) -> float:
        return self.cusip_rate_sum / self.n if self.n else 0.0

    @property
    def avg_isin_rate(self) -> float:
        return self.isin_rate_sum / self.n if self.n else 0.0

    @property
    def avg_rating_overlap(self) -> float:
        return self.rating_overlap_sum / self.n if self.n else 0.0

    @property
    def avg_currency_overlap(self) -> float:
        return self.currency_overlap_sum / self.n if self.n else 0.0

    @property
    def avg_index_overlap(self) -> float:
        return self.index_overlap_sum / self.n if self.n else 0.0

    @property
    def avg_date_rate(self) -> float:
        return self.date_rate_sum / self.n if self.n else 0.0
