"""
schema_loader.py — single source of truth for the canonical schema.

Loads canonical_schema.yaml, validates it on startup, and provides:
  - CanonicalField: one field definition (Pydantic)
  - CanonicalSchema: the full loaded schema (Pydantic)
  - load_schema(): load + validate + print confirmation
  - build_dynamic_row_model(): generate a Pydantic CanonicalLoanRow class
    from the schema so the model and YAML can never silently drift apart

Validation on startup:
  - No duplicate field names
  - Every regex string compiles
  - Every vocabulary list is non-empty (except vocabulary_ref stubs, which warn)
  - value_range has exactly two elements, min <= max
  - dtype is one of {str, float, date, bool}
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic import create_model

# ── CanonicalField Pydantic model ─────────────────────────────────────────────

VALID_DTYPES = {"str", "float", "date", "bool"}
VALID_FINGERPRINT_HINTS = {
    "high_cardinality_text",
    "large_positive_often_round",
    "bounded_integer_bps",
    "bounded_decimal_percent",
    "clustered_near_100",
    "future_dates",
}


class CanonicalField(BaseModel):
    name: str
    dtype: str
    unit: Optional[str] = None
    description: str = ""
    examples: list[str] = Field(default_factory=list)
    regex: Optional[str] = None
    is_identifier: bool = False
    must_be_unique: bool = False
    sums_to_total: bool = False
    value_range: Optional[list[float]] = None
    vocabulary: Optional[list[str]] = None
    vocabulary_ref: Optional[str] = None
    fingerprint_hint: Optional[str] = None

    @field_validator("dtype")
    @classmethod
    def dtype_must_be_known(cls, v: str) -> str:
        if v not in VALID_DTYPES:
            raise ValueError(f"dtype '{v}' is not one of {VALID_DTYPES}")
        return v

    @field_validator("regex")
    @classmethod
    def regex_must_compile(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            try:
                re.compile(v)
            except re.error as e:
                raise ValueError(f"regex '{v}' does not compile: {e}") from e
        return v

    @field_validator("value_range")
    @classmethod
    def value_range_two_elements(cls, v: Optional[list]) -> Optional[list]:
        if v is not None:
            if len(v) != 2:
                raise ValueError(f"value_range must have exactly 2 elements, got {len(v)}")
            if v[0] > v[1]:
                raise ValueError(f"value_range[0]={v[0]} > value_range[1]={v[1]}")
        return v

    @field_validator("vocabulary")
    @classmethod
    def vocabulary_non_empty(cls, v: Optional[list]) -> Optional[list]:
        if v is not None and len(v) == 0:
            raise ValueError("vocabulary must not be empty")
        return v

    @field_validator("fingerprint_hint")
    @classmethod
    def fingerprint_hint_known(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in VALID_FINGERPRINT_HINTS:
            raise ValueError(
                f"fingerprint_hint '{v}' is not one of {VALID_FINGERPRINT_HINTS}"
            )
        return v

    @property
    def compiled_regex(self) -> Optional[re.Pattern]:
        return re.compile(self.regex) if self.regex else None

    @property
    def vocabulary_set(self) -> Optional[set[str]]:
        return set(self.vocabulary) if self.vocabulary else None

    @property
    def has_stub_vocabulary(self) -> bool:
        return self.vocabulary_ref is not None and self.vocabulary is None


class CanonicalSchema(BaseModel):
    fields: list[CanonicalField]
    mappings: dict[str, Any] = Field(default_factory=dict)
    validation: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_duplicate_field_names(self) -> "CanonicalSchema":
        names = [f.name for f in self.fields]
        seen: set[str] = set()
        for n in names:
            if n in seen:
                raise ValueError(f"Duplicate field name in schema: '{n}'")
            seen.add(n)
        return self

    def field_by_name(self, name: str) -> Optional[CanonicalField]:
        return next((f for f in self.fields if f.name == name), None)

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    @property
    def identifier_fields(self) -> list[CanonicalField]:
        return [f for f in self.fields if f.is_identifier]

    @property
    def sum_fields(self) -> list[CanonicalField]:
        return [f for f in self.fields if f.sums_to_total]


# ── Schema loading ─────────────────────────────────────────────────────────────

def load_schema(path: Path | str = "canonical_schema.yaml") -> CanonicalSchema:
    """
    Load canonical_schema.yaml, validate on startup, print a one-line confirmation.

    Raises SystemExit on validation failure so the pipeline never starts with
    a broken schema.
    """
    path = Path(path)
    if not path.exists():
        print(f"FATAL: canonical_schema.yaml not found at {path}", file=sys.stderr)
        sys.exit(1)

    raw = yaml.safe_load(path.read_text())
    if not raw or "fields" not in raw:
        print(f"FATAL: {path} has no 'fields' key", file=sys.stderr)
        sys.exit(1)

    try:
        schema = CanonicalSchema(**raw)
    except Exception as e:
        print(f"FATAL: schema validation failed: {e}", file=sys.stderr)
        sys.exit(1)

    _warn_stubs(schema, path.parent)

    print(
        f"[schema] Loaded {len(schema.fields)} canonical fields from {path.name}",
        file=sys.stderr,
    )
    return schema


def _warn_stubs(schema: CanonicalSchema, schema_dir: Path) -> None:
    """
    For fields with vocabulary_ref, try to load the referenced taxonomy file
    and attach the vocabulary. Warn clearly if the file is missing or is a stub.
    """
    for field in schema.fields:
        if not field.vocabulary_ref:
            continue

        ref_path = schema_dir / f"{field.vocabulary_ref}.yaml"
        if not ref_path.exists():
            print(
                f"[schema] WARNING: field '{field.name}' references vocabulary "
                f"'{field.vocabulary_ref}' but {ref_path} does not exist. "
                f"Vocabulary validation for this field will be SKIPPED.",
                file=sys.stderr,
            )
            continue

        try:
            ref_data = yaml.safe_load(ref_path.read_text()) or {}
            cats = ref_data.get("categories", [])
        except Exception as e:
            print(
                f"[schema] WARNING: could not parse {ref_path}: {e}. "
                f"Skipping vocabulary for '{field.name}'.",
                file=sys.stderr,
            )
            continue

        if not cats:
            print(
                f"[schema] WARNING: {ref_path} has an empty 'categories' list. "
                f"Vocabulary validation for '{field.name}' will be SKIPPED. "
                f"Fill in the TODO stub in {ref_path}.",
                file=sys.stderr,
            )
            continue

        # Mutate the field's vocabulary in place so the rest of the pipeline
        # can use it transparently
        object.__setattr__(field, "vocabulary", cats)


# ── Dynamic Pydantic row model ─────────────────────────────────────────────────

_DTYPE_MAP = {
    "str":   (Optional[str],   None),
    "float": (Optional[float], None),
    "date":  (Optional[str],   None),  # stored as ISO string after normalization
    "bool":  (Optional[bool],  None),
}


def build_dynamic_row_model(schema: CanonicalSchema) -> type[BaseModel]:
    """
    Generate a Pydantic model class `CanonicalLoanRow` with one Optional field
    per canonical schema field. The model is derived entirely from the YAML so
    schema and code cannot silently drift.

    Usage:
        Row = build_dynamic_row_model(schema)
        row = Row(issuer_name="Acme", par_amount=1_000_000.0, ...)
    """
    field_definitions: dict[str, Any] = {}
    for cf in schema.fields:
        py_type, default = _DTYPE_MAP.get(cf.dtype, (Optional[str], None))
        field_definitions[cf.name] = (py_type, Field(default=default, description=cf.description))

    model = create_model("CanonicalLoanRow", **field_definitions)
    return model
