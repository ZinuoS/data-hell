"""
pipeline.py — orchestrates the full normalization pipeline:
  ingest -> fingerprint -> resolve -> validate -> write-back -> emit canonical tape.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from fingerprint import fingerprint_dataframe
from ingest import load_file
from models import MappingResult
from nlp_match import get_normalized_header, validate_token_sets_vs_schema
from references import normalize_moodys, normalize_sp, to_warf_factor
from resolve import build_resolver, resolve_all_columns
from schema_loader import CanonicalSchema, load_schema
from store import LearnedStore
from validate import validate_mapping

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH    = Path("canonical_schema.yaml")
DEFAULT_OVERRIDES_PATH = Path("manual_overrides.yaml")
DEFAULT_STORE_PATH     = Path("learned_store.json")
DEFAULT_AUDIT_DIR      = Path("audit_logs")


class PipelineConfig:
    schema_path:    Path = DEFAULT_SCHEMA_PATH
    overrides_path: Path = DEFAULT_OVERRIDES_PATH
    store_path:     Path = DEFAULT_STORE_PATH
    audit_dir:      Path = DEFAULT_AUDIT_DIR
    output_dir:     Path = Path("output")
    auto_confirm_threshold: float = 0.80
    sheet_name:     str | int | None = None


def run_pipeline(
    source_path: str | Path,
    config: PipelineConfig | None = None,
    human_confirmations: dict[str, str] | None = None,
    schema: CanonicalSchema | None = None,
) -> tuple[pd.DataFrame | None, MappingResult]:
    """
    Full pipeline for one source file.

    human_confirmations: {source_column: canonical_field} from interactive review.
    schema: pre-loaded CanonicalSchema (loaded once and reused across files).
    """
    if config is None:
        config = PipelineConfig()
    if human_confirmations is None:
        human_confirmations = {}

    source_path = Path(source_path)
    audit: list[dict] = []

    def log(entry: dict) -> None:
        audit.append({"ts": datetime.now(timezone.utc).isoformat(), **entry})

    log({"event": "pipeline_start", "file": str(source_path)})

    # ── Load schema (once, or accept pre-loaded) ──────────────────────────────
    if schema is None:
        schema = load_schema(config.schema_path)

    # Validate NLP token coverage at startup
    for warning in validate_token_sets_vs_schema(schema.field_names):
        logger.warning(warning)

    # ── 1. Ingest ─────────────────────────────────────────────────────────────
    try:
        df = load_file(source_path, sheet_name=config.sheet_name)
    except Exception as e:
        log({"event": "ingest_error", "error": str(e)})
        result = MappingResult(source_path=str(source_path))
        result.validation_errors.append(f"Ingest failed: {e}")
        result.audit_log = audit
        return None, result

    log({"event": "ingest_ok", "rows": len(df), "cols": list(df.columns)})

    # ── 2. Fingerprint ────────────────────────────────────────────────────────
    fingerprints = fingerprint_dataframe(df)
    for col, fp in fingerprints.items():
        log({
            "event": "fingerprint", "col": col,
            "numeric_rate": fp.numeric_rate, "null_rate": fp.null_rate,
            "cusip_rate": fp.cusip_rate, "isin_rate": fp.isin_rate,
            "date_rate": fp.date_rate,
        })

    # ── 3. Load state ─────────────────────────────────────────────────────────
    store            = LearnedStore.load(config.store_path)
    schema_fields, manual_overrides = build_resolver(schema, config.overrides_path)

    # Inject human confirmations as ephemeral overrides (highest priority)
    effective_overrides = {**manual_overrides}
    for src_col, cf_name in human_confirmations.items():
        norm = get_normalized_header(src_col)
        effective_overrides[norm] = cf_name
        log({"event": "human_confirmation", "col": src_col, "field": cf_name})

    # ── 4. Resolve ────────────────────────────────────────────────────────────
    result = resolve_all_columns(
        columns=list(df.columns),
        fingerprints=fingerprints,
        schema_fields=schema_fields,
        manual_overrides=effective_overrides,
        store=store,
    )
    result.source_path = str(source_path)

    for cm in result.resolved + result.review_queue:
        log({
            "event":      "column_mapping",
            "source_col": cm.source_column,
            "canonical":  cm.canonical_field,
            "method":     cm.method.value,
            "confidence": cm.confidence,
            "tier":       cm.tier.value,
            "reason":     cm.reason,
        })

    # ── 5. Validate (schema-driven) ───────────────────────────────────────────
    validation_errors = validate_mapping(df, result, schema)
    result.validation_errors = validation_errors
    for err in validation_errors:
        log({"event": "validation_error", "message": err})
    if validation_errors:
        logger.warning("Validation errors in %s:\n  %s",
                       source_path, "\n  ".join(validation_errors))

    # ── 6. Write-back to learned store ────────────────────────────────────────
    for cm in result.resolved:
        if (cm.canonical_field
                and cm.method.value != "manual_override"
                and cm.confidence >= config.auto_confirm_threshold
                and not validation_errors):
            fp = fingerprints.get(cm.source_column)
            store.confirm_mapping(cm.normalized_header, cm.canonical_field,
                                  cm.confidence, fp)
            log({"event": "store_writeback",
                 "header": cm.normalized_header, "field": cm.canonical_field})

    for src_col, cf_name in human_confirmations.items():
        if not validation_errors:
            norm = get_normalized_header(src_col)
            fp   = fingerprints.get(src_col)
            store.confirm_mapping(norm, cf_name, 1.0, fp)
            log({"event": "store_writeback_human", "header": norm, "field": cf_name})

    store.save(config.store_path)

    # ── 7. Emit canonical tape ────────────────────────────────────────────────
    canonical_df = _build_canonical_df(df, result, schema)

    # ── 8. Audit log ──────────────────────────────────────────────────────────
    result.audit_log = audit
    _write_audit_log(audit, source_path, config.audit_dir)

    return canonical_df, result


def _build_canonical_df(
    source_df: pd.DataFrame,
    result: MappingResult,
    schema: CanonicalSchema,
) -> pd.DataFrame:
    """Project source columns onto canonical schema with unit normalizations."""
    norm_rules = yaml.safe_load(
        (Path(DEFAULT_SCHEMA_PATH)).read_text()
    ).get("normalization", {}) if Path(DEFAULT_SCHEMA_PATH).exists() else {}

    rename: dict[str, str] = {
        cm.source_column: cm.canonical_field
        for cm in result.resolved
        if cm.canonical_field and cm.source_column in source_df.columns
    }

    out = source_df[[c for c in rename if c in source_df.columns]].rename(
        columns=rename
    ).copy()

    # ── par_amount: detect thousands and scale ────────────────────────────────
    if "par_amount" in out.columns:
        vals = pd.to_numeric(
            out["par_amount"].astype(str).str.replace(",", ""), errors="coerce"
        )
        threshold = norm_rules.get("par_scale_threshold", 10_000)
        out["par_amount"] = vals * 1_000 if (vals.max(skipna=True) or 0) < threshold else vals

    # ── spread / floor: detect percent and convert to bps ────────────────────
    for sf in ("spread_bps", "floor_bps"):
        cf = schema.field_by_name(sf)
        if sf in out.columns and cf and cf.value_range:
            vals = pd.to_numeric(
                out[sf].astype(str).str.replace(",", ""), errors="coerce"
            )
            # If max < 50 it looks like % not bps
            if (vals.max(skipna=True) or 0) < 50:
                out[sf] = vals * 100
            else:
                out[sf] = vals

    # ── coupon_rate: already in percent per schema, just ensure numeric ───────
    if "coupon_rate" in out.columns:
        out["coupon_rate"] = pd.to_numeric(
            out["coupon_rate"].astype(str).str.replace(",", "").str.replace("%", ""),
            errors="coerce",
        )

    # ── dates to ISO ──────────────────────────────────────────────────────────
    for date_field in ("maturity_date",):
        if date_field in out.columns:
            out[date_field] = pd.to_datetime(
                out[date_field], errors="coerce"
            ).dt.strftime("%Y-%m-%d")

    # ── Moody's rating: normalize via references.py ───────────────────────────
    if "moodys_rating" in out.columns:
        out["moodys_rating"] = (
            out["moodys_rating"].astype(str).str.strip()
            .apply(lambda v: normalize_moodys(v) or v)
        )

    # ── S&P rating: uppercase ─────────────────────────────────────────────────
    if "sp_rating" in out.columns:
        out["sp_rating"] = (
            out["sp_rating"].astype(str).str.strip()
            .apply(lambda v: normalize_sp(v) or v)
        )

    # ── currency / base_rate_index: uppercase ─────────────────────────────────
    for uc_field in ("currency", "base_rate_index"):
        if uc_field in out.columns:
            out[uc_field] = out[uc_field].astype(str).str.strip().str.upper()

    # ── Reorder to canonical schema order ─────────────────────────────────────
    schema_order = schema.field_names
    ordered      = [c for c in schema_order if c in out.columns]
    extra        = [c for c in out.columns if c not in schema_order]
    return out[ordered + extra]


def _write_audit_log(audit: list[dict], source_path: Path, audit_dir: Path) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    log_path = audit_dir / f"{source_path.stem}_{ts}.json"
    log_path.write_text(json.dumps(audit, indent=2))
    logger.info("Audit log written to %s", log_path)
