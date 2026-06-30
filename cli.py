"""
cli.py — interactive entrypoint for the loan-tape normalization pipeline.

Workflow:
  1. Run the pipeline against a source file.
  2. Print a table of proposed mappings (source col | normalized | canonical | confidence | method | reason).
  3. For columns in the review queue, prompt the user interactively.
  4. Confirmed answers write into learned_store.json (via pipeline.py).
  5. Emit the canonical CSV.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from models import ConfidenceTier
from pipeline import PipelineConfig, run_pipeline

# ── ANSI colour codes (disabled if not a TTY) ────────────────────────────────
_USE_COLOUR = sys.stdout.isatty()

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOUR else text

GREEN  = lambda t: _c("32", t)
YELLOW = lambda t: _c("33", t)
RED    = lambda t: _c("31", t)
BOLD   = lambda t: _c("1",  t)
DIM    = lambda t: _c("2",  t)


def _tier_colour(tier: ConfidenceTier, text: str) -> str:
    if tier == ConfidenceTier.HIGH:
        return GREEN(text)
    if tier == ConfidenceTier.MEDIUM:
        return YELLOW(text)
    return RED(text)


def print_mapping_table(resolved, review_queue) -> None:
    """Print the proposed column mapping table to stdout."""
    COLS = ["Source Column", "Normalized Header", "Canonical Field",
            "Conf", "Tier", "Method", "Reason"]
    col_widths = [max(20, len(c)) for c in COLS]

    def row(vals: list[str]) -> str:
        return "  ".join(v.ljust(w) for v, w in zip(vals, col_widths))

    header = row(COLS)
    sep    = "  ".join("-" * w for w in col_widths)
    print()
    print(BOLD("=== Proposed Column Mappings ==="))
    print(header)
    print(sep)

    for cm in sorted(resolved, key=lambda c: c.confidence, reverse=True):
        vals = [
            cm.source_column[:col_widths[0]],
            cm.normalized_header[:col_widths[1]],
            cm.canonical_field or "—",
            f"{cm.confidence:.2f}",
            cm.tier.value,
            cm.method.value,
            cm.reason[:60],
        ]
        line = row(vals)
        print(_tier_colour(cm.tier, line))

    if review_queue:
        print()
        print(BOLD(RED("=== Review Queue (needs human input) ===")))
        print(header)
        print(sep)
        for cm in review_queue:
            vals = [
                cm.source_column[:col_widths[0]],
                cm.normalized_header[:col_widths[1]],
                cm.canonical_field or "???",
                f"{cm.confidence:.2f}",
                "REVIEW",
                cm.method.value,
                cm.reason[:60],
            ]
            print(RED(row(vals)))

    print()


def interactive_review(
    review_queue,
    canonical_fields: list[str],
) -> dict[str, str]:
    """
    Prompt user for each review-queue column.
    Returns {source_column: canonical_field | "skip"}.
    """
    if not review_queue:
        return {}

    print(BOLD("\n--- Interactive Review ---"))
    print("For each flagged column, enter the canonical field name or one of:")
    print("  'skip'  — leave unresolved (will not appear in canonical tape)")
    print("  '?'     — list available canonical fields")
    print()

    confirmations: dict[str, str] = {}
    for cm in review_queue:
        while True:
            prompt = (
                f"  Column: {BOLD(cm.source_column)}\n"
                f"  Normalized: {cm.normalized_header}\n"
                f"  Best guess: {cm.canonical_field or 'none'} "
                f"(conf={cm.confidence:.2f}, {cm.reason[:80]})\n"
                f"  -> canonical field [Enter to accept guess / skip / ?]: "
            )
            try:
                answer = input(prompt).strip()
            except EOFError:
                print("\n(EOF — skipping remaining review items)")
                break

            if answer == "?":
                print("    Available fields:", ", ".join(canonical_fields))
                continue
            if answer == "" and cm.canonical_field:
                confirmations[cm.source_column] = cm.canonical_field
                print(f"    Accepted: {GREEN(cm.canonical_field)}\n")
                break
            if answer == "skip" or (answer == "" and not cm.canonical_field):
                print(f"    Skipped.\n")
                break
            if answer in canonical_fields:
                confirmations[cm.source_column] = answer
                print(f"    Confirmed: {GREEN(answer)}\n")
                break
            print(f"    Unknown field '{answer}'. Type '?' to list available fields.")

    return confirmations


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="loan-tape",
        description="Normalize messy loan-tape files to a canonical schema.",
    )
    parser.add_argument("source", help="Path to the source Excel or CSV file")
    parser.add_argument(
        "--schema", default="canonical_schema.yaml",
        help="Path to canonical_schema.yaml (default: canonical_schema.yaml)"
    )
    parser.add_argument(
        "--overrides", default="manual_overrides.yaml",
        help="Path to manual_overrides.yaml (default: manual_overrides.yaml)"
    )
    parser.add_argument(
        "--store", default="learned_store.json",
        help="Path to learned_store.json (default: learned_store.json)"
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Directory for canonical tape output (default: output/)"
    )
    parser.add_argument(
        "--audit-dir", default="audit_logs",
        help="Directory for audit logs (default: audit_logs/)"
    )
    parser.add_argument(
        "--sheet", default=None,
        help="Excel sheet name or index (default: first sheet)"
    )
    parser.add_argument(
        "--no-interactive", action="store_true",
        help="Skip interactive review (review-queue items left unresolved)"
    )
    parser.add_argument(
        "--log-level", default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(levelname)s %(name)s: %(message)s")

    config = PipelineConfig()
    config.schema_path    = Path(args.schema)
    config.overrides_path = Path(args.overrides)
    config.store_path     = Path(args.store)
    config.output_dir     = Path(args.output_dir)
    config.audit_dir      = Path(args.audit_dir)
    config.sheet_name     = args.sheet

    source_path = Path(args.source)
    if not source_path.exists():
        print(RED(f"Error: file not found: {source_path}"), file=sys.stderr)
        return 1

    print(f"\nProcessing: {BOLD(str(source_path))}")

    # ── Load schema once and reuse ────────────────────────────────────────────
    from schema_loader import load_schema
    schema = load_schema(config.schema_path)
    canonical_fields = schema.field_names

    canonical_df, result = run_pipeline(source_path, config, human_confirmations={},
                                        schema=schema)

    print_mapping_table(result.resolved, result.review_queue)

    # ── Validation summary ────────────────────────────────────────────────────
    if result.validation_errors:
        print(BOLD(RED("Validation Errors:")))
        for e in result.validation_errors:
            print(f"  {RED('!')} {e}")
        print()

    if result.audit_log:
        audit_events = [e for e in result.audit_log if e.get("event") == "store_writeback"]
        if audit_events:
            print(DIM(f"  Wrote {len(audit_events)} confirmed mappings to learned store."))

    # ── Interactive review ─────────────────────────────────────────────────────
    human_confirmations: dict[str, str] = {}
    if result.review_queue and not args.no_interactive:
        human_confirmations = interactive_review(result.review_queue, canonical_fields)

    # ── Second pass with confirmations (if any) ───────────────────────────────
    if human_confirmations:
        print("\nRe-running pipeline with your confirmations...")
        canonical_df, result = run_pipeline(
            source_path, config, human_confirmations=human_confirmations
        )
        print_mapping_table(result.resolved, result.review_queue)

    # ── Emit canonical tape ───────────────────────────────────────────────────
    if canonical_df is not None and not canonical_df.empty:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = config.output_dir / f"{source_path.stem}_canonical.csv"
        canonical_df.to_csv(out_path, index=False)
        print(GREEN(f"\nCanonical tape written to: {out_path}"))
        print(f"  {len(canonical_df)} rows, {len(canonical_df.columns)} canonical columns")
    else:
        print(YELLOW("\nNo canonical output produced (blocking errors or no resolved columns)."))

    # ── Still-unresolved summary ───────────────────────────────────────────────
    remaining = [c for c in result.review_queue if c.source_column not in human_confirmations]
    if remaining:
        print(YELLOW(f"\n{len(remaining)} column(s) still unresolved:"))
        for cm in remaining:
            print(f"  {cm.source_column!r} — {cm.reason}")
        print(
            "\nTip: add them to manual_overrides.yaml under 'overrides:' "
            "using their normalized header (shown in the table above)."
        )

    return 0 if not result.validation_errors else 2


if __name__ == "__main__":
    sys.exit(main())
