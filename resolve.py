"""
resolve.py — priority cascade that assigns source columns to canonical fields.

Priority order:
  1. manual_overrides.yaml (normalized_header -> canonical_field)
  2. learned_store.json header index (seen before, confirmed)
  3. nlp_match.py lexical header score
  4. fingerprint.py content score (schema-driven via CanonicalField metadata)
  5. Hungarian assignment (scipy linear_sum_assignment) over combined score matrix
  6. Low-confidence / conflicting -> human review queue

Content score is weighted to DOMINATE when NLP and content disagree:
  combined = 0.35 * nlp_score + 0.65 * content_score

All core logic is PURE (data in, result out, no I/O).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from fingerprint import ColumnFingerprint, score_fingerprint_vs_schema_field
from models import (
    ColumnMapping,
    ConfidenceTier,
    MappingResult,
    ResolutionMethod,
)
from nlp_match import get_normalized_header, match_header
from schema_loader import CanonicalField, CanonicalSchema, load_schema
from store import LearnedStore

HIGH_THRESHOLD   = 0.80
MEDIUM_THRESHOLD = 0.50
CONTENT_WEIGHT   = 0.65
NLP_WEIGHT       = 0.35


def _tier(score: float, force_review: bool = False) -> ConfidenceTier:
    if force_review:
        return ConfidenceTier.REVIEW
    if score >= HIGH_THRESHOLD:
        return ConfidenceTier.HIGH
    if score >= MEDIUM_THRESHOLD:
        return ConfidenceTier.MEDIUM
    return ConfidenceTier.LOW


def load_manual_overrides(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return dict(data.get("overrides") or {})


# ── Pure core: resolve a single column ───────────────────────────────────────

def resolve_column(
    raw_header: str,
    fingerprint: ColumnFingerprint,
    schema_fields: list[CanonicalField],
    manual_overrides: dict[str, str],
    store: LearnedStore,
) -> ColumnMapping:
    """
    Run priority cascade for a SINGLE column. Pure function (no I/O).
    Returns a ColumnMapping with method, score, tier, reason.
    """
    normalized = get_normalized_header(raw_header)
    field_names = [f.name for f in schema_fields]
    field_by_name = {f.name: f for f in schema_fields}

    # ── Priority 1: manual override ──────────────────────────────────────────
    if normalized in manual_overrides:
        cf_name = manual_overrides[normalized]
        return ColumnMapping(
            source_column=raw_header,
            normalized_header=normalized,
            canonical_field=cf_name,
            confidence=1.0,
            tier=ConfidenceTier.HIGH,
            method=ResolutionMethod.MANUAL_OVERRIDE,
            reason=f"manual override -> '{cf_name}'",
        )

    # ── Priority 2: learned header index ─────────────────────────────────────
    learned = store.lookup_header(normalized)
    if learned is not None:
        cf_name, conf = learned
        return ColumnMapping(
            source_column=raw_header,
            normalized_header=normalized,
            canonical_field=cf_name,
            confidence=conf,
            tier=_tier(conf),
            method=ResolutionMethod.LEARNED_HEADER,
            reason=f"learned header index -> '{cf_name}' (conf={conf:.2f})",
        )

    # ── Priority 3+4: NLP + content scores ───────────────────────────────────
    nlp_results = match_header(raw_header, field_names, top_n=len(field_names))
    nlp_scores  = {r.canonical_field: r.score for r in nlp_results}
    nlp_reasons = {r.canonical_field: r.reason for r in nlp_results}

    content_scores: dict[str, float] = {}
    for cf in schema_fields:
        profile = store.get_profile(cf.name)
        content_scores[cf.name] = score_fingerprint_vs_schema_field(fingerprint, cf, profile)

    best_cf_name: str | None = None
    best_combined = 0.0
    best_reason   = "no match found"

    for cf_name in field_names:
        nlp  = nlp_scores.get(cf_name, 0.0)
        cont = content_scores.get(cf_name, 0.0)
        comb = NLP_WEIGHT * nlp + CONTENT_WEIGHT * cont
        if comb > best_combined:
            best_combined = comb
            best_cf_name  = cf_name
            best_reason   = (
                f"NLP {nlp:.2f} ({nlp_reasons.get(cf_name, '')}); "
                f"content {cont:.2f}; combined {comb:.2f}"
            )

    if best_combined < MEDIUM_THRESHOLD or best_cf_name is None:
        return ColumnMapping(
            source_column=raw_header,
            normalized_header=normalized,
            canonical_field=None,
            confidence=best_combined,
            tier=ConfidenceTier.LOW,
            method=ResolutionMethod.UNRESOLVED,
            reason=f"low confidence ({best_combined:.2f}); needs human review",
            nlp_score=nlp_scores.get(best_cf_name or "", 0.0),
            content_score=content_scores.get(best_cf_name or "", 0.0),
            needs_review=True,
        )

    top_nlp  = nlp_scores.get(best_cf_name, 0.0)
    top_cont = content_scores.get(best_cf_name, 0.0)
    method   = (
        ResolutionMethod.NLP_LEXICAL
        if top_nlp >= top_cont
        else ResolutionMethod.CONTENT_FINGERPRINT
    )

    return ColumnMapping(
        source_column=raw_header,
        normalized_header=normalized,
        canonical_field=best_cf_name,
        confidence=best_combined,
        tier=_tier(best_combined),
        method=method,
        reason=best_reason,
        nlp_score=top_nlp,
        content_score=top_cont,
        needs_review=best_combined < HIGH_THRESHOLD,
    )


# ── Hungarian global assignment ───────────────────────────────────────────────

def resolve_all_columns(
    columns: list[str],
    fingerprints: dict[str, ColumnFingerprint],
    schema_fields: list[CanonicalField],
    manual_overrides: dict[str, str],
    store: LearnedStore,
) -> MappingResult:
    """
    Resolve ALL columns to canonical fields using the priority cascade + Hungarian.
    """
    result = MappingResult(source_path="")
    field_names   = [f.name for f in schema_fields]
    field_by_name = {f.name: f for f in schema_fields}

    pre_resolved: dict[str, ColumnMapping] = {}
    unresolved_cols: list[str] = []

    # ── Pass 1: manual overrides + high-confidence learned index ─────────────
    for col in columns:
        normalized = get_normalized_header(col)
        fp = fingerprints.get(col, ColumnFingerprint(column_name=col))

        if normalized in manual_overrides:
            cm = resolve_column(col, fp, schema_fields, manual_overrides, store)
            pre_resolved[col] = cm
            continue

        learned = store.lookup_header(normalized)
        if learned is not None and learned[1] >= HIGH_THRESHOLD:
            cm = resolve_column(col, fp, schema_fields, manual_overrides, store)
            pre_resolved[col] = cm
            continue

        unresolved_cols.append(col)

    # ── Pass 2: Hungarian over remaining columns x remaining fields ───────────
    already_assigned = {cm.canonical_field for cm in pre_resolved.values() if cm.canonical_field}
    remaining_fields = [f for f in schema_fields if f.name not in already_assigned]

    if unresolved_cols and remaining_fields:
        n_c = len(unresolved_cols)
        n_f = len(remaining_fields)
        nlp_mat     = np.zeros((n_c, n_f))
        content_mat = np.zeros((n_c, n_f))

        for i, col in enumerate(unresolved_cols):
            fp = fingerprints.get(col, ColumnFingerprint(column_name=col))
            nlp_res   = match_header(col, [f.name for f in remaining_fields],
                                     top_n=len(remaining_fields))
            nlp_by_f  = {r.canonical_field: r.score for r in nlp_res}
            for j, cf in enumerate(remaining_fields):
                nlp_mat[i, j]     = nlp_by_f.get(cf.name, 0.0)
                profile            = store.get_profile(cf.name)
                content_mat[i, j] = score_fingerprint_vs_schema_field(fp, cf, profile)

        combined_mat = NLP_WEIGHT * nlp_mat + CONTENT_WEIGHT * content_mat
        row_ind, col_ind = linear_sum_assignment(-combined_mat)

        assigned_by_row = set(row_ind)
        for i, j in zip(row_ind, col_ind):
            col    = unresolved_cols[i]
            cf     = remaining_fields[j]
            score  = float(combined_mat[i, j])
            fp     = fingerprints.get(col, ColumnFingerprint(column_name=col))
            nlp_s  = float(nlp_mat[i, j])
            cont_s = float(content_mat[i, j])
            normalized = get_normalized_header(col)

            nlp_res    = match_header(col, [cf.name], top_n=1)
            nlp_reason = nlp_res[0].reason if nlp_res else ""
            method = (
                ResolutionMethod.COMBINED_HUNGARIAN
                if score >= MEDIUM_THRESHOLD
                else ResolutionMethod.UNRESOLVED
            )

            needs_review = score < HIGH_THRESHOLD
            pre_resolved[col] = ColumnMapping(
                source_column=col,
                normalized_header=normalized,
                canonical_field=cf.name if score >= MEDIUM_THRESHOLD else None,
                confidence=score,
                tier=_tier(score, score < MEDIUM_THRESHOLD),
                method=method,
                reason=(
                    f"Hungarian: NLP {nlp_s:.2f} ({nlp_reason}); "
                    f"content {cont_s:.2f}; combined {score:.2f}"
                ),
                nlp_score=nlp_s,
                content_score=cont_s,
                needs_review=needs_review,
            )

        # Columns not reached by Hungarian (n_c > n_f)
        for i, col in enumerate(unresolved_cols):
            if col not in pre_resolved:
                normalized = get_normalized_header(col)
                pre_resolved[col] = ColumnMapping(
                    source_column=col,
                    normalized_header=normalized,
                    canonical_field=None,
                    confidence=0.0,
                    tier=ConfidenceTier.REVIEW,
                    method=ResolutionMethod.UNRESOLVED,
                    reason="no canonical field available for assignment",
                    needs_review=True,
                )

    # ── Constraint warnings ───────────────────────────────────────────────────
    assigned_fields = {cm.canonical_field for cm in pre_resolved.values() if cm.canonical_field}
    id_fields = {f.name for f in schema_fields if f.is_identifier}
    if not (id_fields & assigned_fields):
        result.audit_log.append({
            "type":    "constraint_warning",
            "message": f"No identifier field ({id_fields}) was mapped.",
        })
    if "par_amount" not in assigned_fields:
        result.audit_log.append({
            "type":    "constraint_warning",
            "message": "par_amount column not mapped.",
        })

    # ── Partition resolved / review ────────────────────────────────────────────
    for cm in pre_resolved.values():
        if cm.needs_review or cm.canonical_field is None:
            result.review_queue.append(cm)
        else:
            result.resolved.append(cm)

    return result


def build_resolver(
    schema: CanonicalSchema,
    overrides_path: Path,
) -> tuple[list[CanonicalField], dict[str, str]]:
    """Load schema fields and manual overrides for use by pipeline.py."""
    manual_overrides = load_manual_overrides(overrides_path)
    return schema.fields, manual_overrides
