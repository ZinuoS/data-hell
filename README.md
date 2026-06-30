# Loan Tape Normalization Pipeline

A deterministic, PM-agnostic pipeline that ingests messy Excel/CSV loan schedules from any CLO manager and maps every column to a single canonical schema — no LLM, no per-manager code paths.

## How it works

Three strictly separate config files own the knowledge:

| File | Owner | Purpose |
|------|-------|---------|
| `canonical_schema.yaml` | Human (rarely) | Authoritative field definitions. Never touched by the pipeline. |
| `manual_overrides.yaml` | Human (anytime) | Hard-coded header→field overrides. Pipeline never writes here. |
| `learned_store.json` | Machine only | Accumulated mappings from confirmed runs. Never hand-edit. |

### Resolution cascade (highest priority first)

1. **Manual override** — exact match in `manual_overrides.yaml` → confidence 1.0
2. **Learned header** — header seen before, confirmed as correct → high confidence
3. **NLP lexical** — deterministic token-set overlap + rapidfuzz edit-distance (no LLM)
4. **Content fingerprint** — data profile (regex hit-rates, numeric distributions, vocabulary overlap) scored against each field's `fingerprint_hint`, `value_range`, `vocabulary`, and `regex`
5. **Hungarian assignment** — global one-to-one optimal assignment via `scipy.linear_sum_assignment`
6. **Review queue** — low-confidence columns flagged for human review, never silently coerced

Content score weight is 0.65, NLP weight is 0.35 — fingerprint dominates.

## Quick start

### Install dependencies

```bash
pip install pandas numpy openpyxl scipy rapidfuzz pyyaml pydantic
```

### Run on a file

```bash
python3 cli.py path/to/loan_tape.xlsx
python3 cli.py path/to/loan_tape.csv --output ./output/
```

### Run on a directory (batch)

```bash
python3 cli.py ./manager_files/ --output ./normalized/
```

### Flags

```
--output DIR      Where to write normalized CSVs (default: ./output/)
--schema FILE     Path to canonical_schema.yaml (default: canonical_schema.yaml)
--overrides FILE  Path to manual_overrides.yaml (default: manual_overrides.yaml)
--store FILE      Path to learned_store.json (default: learned_store.json)
--audit DIR       Where to write audit logs (default: ./audit_logs/)
--no-learn        Do not update learned_store.json after this run
--confirm         Prompt for human confirmation before writing learned mappings
```

## Adding a new manager's file

No code changes required. Just run:

```bash
python3 cli.py new_manager_tape.xlsx --confirm
```

The pipeline will:
1. Map columns using NLP + content fingerprinting
2. Print a mapping table with confidence scores
3. Flag any low-confidence columns in the **review queue** — you decide each one
4. Write confirmed mappings to `learned_store.json` automatically

If a column keeps mapping wrong, add a one-line entry to `manual_overrides.yaml`:

```yaml
overrides:
  "their weird header name": "canonical_field_name"
```

## Schema fields

Defined in `canonical_schema.yaml`. The 17 canonical fields are:

| Field | Type | Description |
|-------|------|-------------|
| `issuer_name` | str | Borrower / obligor legal name |
| `cusip` | str | 9-character CUSIP identifier |
| `isin` | str | 12-character ISIN identifier |
| `loanx_id` | str | LoanX / Bloomberg loan identifier |
| `par_amount` | float | Face / outstanding balance (USD) |
| `spread_bps` | float | Floating spread over base rate (bps) |
| `base_rate_index` | str | Floating rate index (SOFR, LIBOR, …) |
| `coupon_rate` | float | All-in coupon as decimal percent |
| `floor_bps` | float | Rate floor (bps) |
| `price` | float | Dollar price (clean, mid) |
| `maturity_date` | date | Final legal maturity |
| `moodys_rating` | str | Moody's credit rating |
| `sp_rating` | str | S&P credit rating |
| `moodys_industry` | str | Moody's CLO industry classification |
| `currency` | str | ISO 4217 currency code |
| `country` | str | Borrower domicile (ISO 3166) |
| `lien_type` | str | Lien seniority (First Lien, Second Lien, …) |

## Editing the schema

`canonical_schema.yaml` is the single source of truth. Pydantic models are generated from it at startup — the pipeline will fail loudly if a field definition is malformed. Startup prints:

```
[schema] Loaded 17 canonical fields from canonical_schema.yaml
```

Each field supports:
- `fingerprint_hint` — semantic hint driving content scoring (`high_cardinality_text`, `large_positive_often_round`, `bounded_integer_bps`, `bounded_decimal_percent`, `clustered_near_100`, `future_dates`)
- `value_range` — numeric bounds for range-scoring
- `vocabulary` — closed vocabulary for overlap-scoring
- `regex` — identifier format validation

## Moody's industry taxonomy

`moodys_industry_taxonomy.yaml` is a stub. Replace the placeholder list with the official Moody's 35-category CLO industry taxonomy. See the TODO comment in that file.

## Rating crosswalk

`references.py` contains the S&P↔Moody's crosswalk and WARF factor table:

```python
from references import sp_to_moodys, to_warf_factor
sp_to_moodys("BB+")    # → "Ba1"
to_warf_factor("Ba1")  # → 500
```

## Tests

```bash
python3 -m pytest tests/ -v
```

Golden-file regression tests compare canonical output across runs. Regenerate golden files after an intentional schema change:

```bash
python3 -m pytest tests/test_golden.py --regen
```

## Project layout

```
loan_tape_pipeline/
├── canonical_schema.yaml          # Schema (human-edited, never written by pipeline)
├── manual_overrides.yaml          # Hard overrides (human-edited, never written by pipeline)
├── learned_store.json             # Machine-written mapping memory (never hand-edit)
├── moodys_industry_taxonomy.yaml  # Stub — fill in official taxonomy
├── references.py                  # S&P↔Moody's crosswalk + WARF factors
├── schema_loader.py               # Single source of truth loader + Pydantic model gen
├── ingest.py                      # Excel/CSV ingest with header-row detection
├── fingerprint.py                 # Schema-driven content profiling
├── nlp_match.py                   # Deterministic token-set + fuzzy NLP matching
├── store.py                       # LearnedStore with Welford incremental stats
├── resolve.py                     # Priority cascade + Hungarian assignment
├── validate.py                    # Schema-driven validation
├── pipeline.py                    # Orchestrator
├── cli.py                         # Command-line interface
└── tests/
    ├── test_schema_loader.py
    ├── test_fingerprint.py
    ├── test_nlp_match.py
    ├── test_resolve.py
    └── test_golden.py             # Golden-file regression harness
```
