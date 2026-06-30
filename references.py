"""
references.py — S&P <-> Moody's notch crosswalk and WARF rating factors.

Separate module so it is inspectable and editable without touching pipeline code.
All mappings are deterministic lookups; no model or inference involved.

Sources:
  - S&P<->Moody's equivalence: standard notch crosswalk used by rating agencies
  - WARF factors: Moody's published rating factors (CLO methodology)
"""
from __future__ import annotations

from typing import Optional

# ── S&P -> Moody's notch crosswalk ────────────────────────────────────────────
# Key: canonical S&P rating string (upper-case)
# Value: canonical Moody's rating string
SP_TO_MOODYS: dict[str, str] = {
    "AAA":  "Aaa",
    "AA+":  "Aa1",
    "AA":   "Aa2",
    "AA-":  "Aa3",
    "A+":   "A1",
    "A":    "A2",
    "A-":   "A3",
    "BBB+": "Baa1",
    "BBB":  "Baa2",
    "BBB-": "Baa3",
    "BB+":  "Ba1",
    "BB":   "Ba2",
    "BB-":  "Ba3",
    "B+":   "B1",
    "B":    "B2",
    "B-":   "B3",
    "CCC+": "Caa1",
    "CCC":  "Caa2",
    "CCC-": "Caa3",
    "CC":   "Ca",
    "C":    "C",
    "D":    "C",   # default -> lowest Moody's category
}

# ── Moody's -> S&P notch crosswalk ────────────────────────────────────────────
MOODYS_TO_SP: dict[str, str] = {v: k for k, v in SP_TO_MOODYS.items() if k != "D"}
# Explicit override for Ca (two S&P equivalents — use CC as primary)
MOODYS_TO_SP["Ca"] = "CC"

# ── Moody's -> WARF rating factors ────────────────────────────────────────────
# Standard Moody's published rating factors as used in CLO diversity / WARF calcs.
# Source: Moody's "Approach to Rating CLOs" methodology.
# These values are stable but verify against the current methodology document
# before use in production MVOC calculations.
WARF_FACTORS: dict[str, int] = {
    "Aaa":  1,
    "Aa1":  10,
    "Aa2":  20,
    "Aa3":  40,
    "A1":   70,
    "A2":   120,
    "A3":   180,
    "Baa1": 260,
    "Baa2": 360,
    "Baa3": 610,
    "Ba1":  940,
    "Ba2":  1350,
    "Ba3":  1766,
    "B1":   2220,
    "B2":   2720,
    "B3":   3490,
    "Caa1": 4770,
    "Caa2": 6500,
    "Caa3": 8070,
    "Ca":   10000,
    "C":    10000,
}

# ── Moody's rating normalization aliases ──────────────────────────────────────
# Maps non-canonical representations to the canonical Moody's string.
# Used during normalization so incoming data is always mapped before lookup.
MOODYS_ALIASES: dict[str, str] = {
    # All-caps variants (common in spreadsheets)
    "AAA":  "Aaa",
    "AA1":  "Aa1",
    "AA2":  "Aa2",
    "AA3":  "Aa3",
    "BAA1": "Baa1",
    "BAA2": "Baa2",
    "BAA3": "Baa3",
    "BA1":  "Ba1",
    "BA2":  "Ba2",
    "BA3":  "Ba3",
    "B1":   "B1",
    "B2":   "B2",
    "B3":   "B3",
    "CAA1": "Caa1",
    "CAA2": "Caa2",
    "CAA3": "Caa3",
    "CA":   "Ca",
    "C":    "C",
    # With spaces
    "Baa 1": "Baa1",
    "Baa 2": "Baa2",
    "Baa 3": "Baa3",
    "Ba 1":  "Ba1",
    "Ba 2":  "Ba2",
    "Ba 3":  "Ba3",
    "Caa 1": "Caa1",
    "Caa 2": "Caa2",
    "Caa 3": "Caa3",
}


def normalize_moodys(raw: str) -> Optional[str]:
    """
    Normalize a raw Moody's rating string to canonical form.
    Returns None if unrecognized.
    """
    s = str(raw).strip()
    # Try exact match first
    if s in WARF_FACTORS:
        return s
    # Try alias lookup (case-insensitive via upper)
    alias = MOODYS_ALIASES.get(s) or MOODYS_ALIASES.get(s.upper())
    if alias:
        return alias
    # Try upper-case alias
    return MOODYS_ALIASES.get(s.upper())


def normalize_sp(raw: str) -> Optional[str]:
    """
    Normalize a raw S&P rating string to canonical form (uppercase).
    Returns None if unrecognized.
    """
    s = str(raw).strip().upper()
    if s in SP_TO_MOODYS:
        return s
    return None


def sp_to_moodys(sp: str) -> Optional[str]:
    """Convert an S&P rating to its Moody's notch equivalent."""
    canon = normalize_sp(sp)
    return SP_TO_MOODYS.get(canon) if canon else None


def moodys_to_sp(moodys: str) -> Optional[str]:
    """Convert a Moody's rating to its S&P notch equivalent."""
    canon = normalize_moodys(moodys)
    return MOODYS_TO_SP.get(canon) if canon else None


def to_warf_factor(moodys: str) -> Optional[int]:
    """Return the WARF rating factor for a Moody's rating."""
    canon = normalize_moodys(moodys)
    return WARF_FACTORS.get(canon) if canon else None
