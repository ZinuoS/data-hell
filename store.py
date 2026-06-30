"""
store.py — LearnedStore: global brain for header->field mappings and field content profiles.

Machine-written to learned_store.json. Humans never edit it.
Uses Welford incremental statistics for running mean/std without storing history.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Optional

from models import FieldContentProfile, LearnedHeaderEntry, ColumnFingerprint

DEFAULT_STORE_PATH = Path("learned_store.json")

_RESERVOIR_CAP = 200


class LearnedStore:
    """
    Global accumulated knowledge across all files processed.

    header_index: normalized_header -> {canonical_field -> LearnedHeaderEntry}
    field_profiles: canonical_field -> FieldContentProfile
    """

    def __init__(self) -> None:
        # normalized_header -> canonical_field -> LearnedHeaderEntry
        self.header_index: dict[str, dict[str, LearnedHeaderEntry]] = {}
        # canonical_field -> FieldContentProfile
        self.field_profiles: dict[str, FieldContentProfile] = {}

    # ── Serialization ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "header_index": {
                h: {cf: e.model_dump() for cf, e in entries.items()}
                for h, entries in self.header_index.items()
            },
            "field_profiles": {
                cf: p.model_dump() for cf, p in self.field_profiles.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LearnedStore":
        store = cls()
        for h, entries in data.get("header_index", {}).items():
            store.header_index[h] = {
                cf: LearnedHeaderEntry(**e) for cf, e in entries.items()
            }
        for cf, p in data.get("field_profiles", {}).items():
            store.field_profiles[cf] = FieldContentProfile(**p)
        return store

    def save(self, path: Path = DEFAULT_STORE_PATH) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path = DEFAULT_STORE_PATH) -> "LearnedStore":
        if not path.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text()))
        except (json.JSONDecodeError, KeyError):
            return cls()

    # ── Header index operations ───────────────────────────────────────────────

    def lookup_header(self, normalized_header: str) -> Optional[tuple[str, float]]:
        """
        Return (canonical_field, confidence) for best-known mapping of this header,
        or None if never seen.
        """
        entries = self.header_index.get(normalized_header)
        if not entries:
            return None
        best_cf = max(entries, key=lambda cf: entries[cf].vote_count)
        entry = entries[best_cf]
        confidence = entry.mean_confidence
        return best_cf, confidence

    def record_header_mapping(
        self,
        normalized_header: str,
        canonical_field: str,
        confidence: float,
    ) -> None:
        """Increment vote count and update running confidence for a confirmed mapping."""
        if normalized_header not in self.header_index:
            self.header_index[normalized_header] = {}
        entries = self.header_index[normalized_header]
        if canonical_field not in entries:
            entries[canonical_field] = LearnedHeaderEntry(
                canonical_field=canonical_field,
                vote_count=0,
                total_confidence=0.0,
            )
        e = entries[canonical_field]
        e.vote_count += 1
        e.total_confidence += confidence

    # ── Field content profile operations ─────────────────────────────────────

    def get_profile(self, canonical_field: str) -> Optional[FieldContentProfile]:
        return self.field_profiles.get(canonical_field)

    def update_profile_from_fingerprint(
        self,
        canonical_field: str,
        fp: ColumnFingerprint,
    ) -> None:
        """
        Incrementally update a field's content profile using Welford's algorithm
        so we never need to re-read historical data.
        """
        if canonical_field not in self.field_profiles:
            self.field_profiles[canonical_field] = FieldContentProfile(
                canonical_field=canonical_field
            )
        p = self.field_profiles[canonical_field]

        # Welford update for value mean/variance (numeric columns only)
        if fp.value_mean is not None and fp.numeric_rate > 0.5:
            p.n += 1
            delta = fp.value_mean - p.mean
            p.mean += delta / p.n
            delta2 = fp.value_mean - p.mean
            p.m2 += delta * delta2

            if fp.value_min is not None and fp.value_min < p.value_min:
                p.value_min = fp.value_min
            if fp.value_max is not None and fp.value_max > p.value_max:
                p.value_max = fp.value_max
        elif p.n == 0:
            p.n = 1

        # Running sums (treated as per-column averages across files)
        p.numeric_rate_sum += fp.numeric_rate
        p.null_rate_sum    += fp.null_rate
        p.cusip_rate_sum   += fp.cusip_rate
        p.isin_rate_sum    += fp.isin_rate
        p.rating_overlap_sum  += fp.rating_overlap
        p.currency_overlap_sum += fp.currency_overlap
        p.index_overlap_sum  += fp.index_overlap
        p.date_rate_sum     += fp.date_rate

        # Reservoir sampling for values
        p.reservoir = _reservoir_extend(p.reservoir, fp.sample_values, _RESERVOIR_CAP)

    def confirm_mapping(
        self,
        normalized_header: str,
        canonical_field: str,
        confidence: float,
        fingerprint: Optional[ColumnFingerprint],
    ) -> None:
        """
        Called after a mapping passes validation. Records header vote and updates
        content profile. This is the ONLY write path into the learned store.
        """
        self.record_header_mapping(normalized_header, canonical_field, confidence)
        if fingerprint is not None:
            self.update_profile_from_fingerprint(canonical_field, fingerprint)


def _reservoir_extend(existing: list[str], new_vals: list[str], cap: int) -> list[str]:
    result = list(existing)
    for v in new_vals:
        if len(result) < cap:
            result.append(v)
        else:
            idx = random.randint(0, cap)
            if idx < cap:
                result[idx] = v
    return result
