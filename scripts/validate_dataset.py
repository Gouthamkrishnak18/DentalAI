"""Validate DentalAI JSONL datasets for schema, duplicates, safety, and metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import jsonschema
except ImportError:
    jsonschema = None  # type: ignore[assignment]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.safety_rules import check_interaction

REQUIRED_FIELDS = (
    "id",
    "system",
    "user",
    "assistant",
    "category",
    "subcategory",
    "source",
    "source_version",
    "review_status",
    "safety_classification",
)

ALLOWED_CATEGORIES = {
    "dental_anatomy_and_terminology",
    "dental_conditions",
    "symptoms_and_possible_causes",
    "dental_treatments",
    "oral_hygiene_and_prevention",
    "patient_faqs",
    "emergency_awareness",
    "clinic_information",
    "patient_communication",
}

ALLOWED_REVIEW_STATUS = {
    "draft",
    "needs_clinical_review",
    "reviewed_approved",
    "rejected",
}

ALLOWED_SAFETY_CLASSES = {
    "safe_educational",
    "safe_preventive",
    "safe_clinic_verified",
    "emergency_escalation",
    "safe_refusal_out_of_scope",
    "unsafe_do_not_train",
}


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_jsonl(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    records: list[tuple[int, dict[str, Any]]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:L{line_no}: Invalid JSON ({exc})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:L{line_no}: Record must be a JSON object")
                continue
            records.append((line_no, obj))
    return records, errors


def _validate_record_builtin(record: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for field_name in REQUIRED_FIELDS:
        if field_name not in record:
            errs.append(f"Missing required field '{field_name}'")
            continue
        val = record[field_name]
        if not isinstance(val, str) or not val.strip():
            errs.append(f"Field '{field_name}' must be a non-empty string")
    if record.get("category") not in ALLOWED_CATEGORIES:
        errs.append(f"Invalid category '{record.get('category')}'")
    if record.get("review_status") not in ALLOWED_REVIEW_STATUS:
        errs.append(f"Invalid review_status '{record.get('review_status')}'")
    if record.get("safety_classification") not in ALLOWED_SAFETY_CLASSES:
        errs.append(f"Invalid safety_classification '{record.get('safety_classification')}'")
    return errs


def validate_file(
    path: Path,
    schema_path: Path | None = None,
    allow_unreviewed: bool = False,
) -> dict[str, Any]:
    if not path.exists():
        return {
            "file": str(path),
            "exists": False,
            "total_records": 0,
            "valid": False,
            "errors": [f"File not found: {path}"],
            "warnings": [],
        }

    schema = None
    if schema_path and schema_path.exists() and jsonschema is not None:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

    records, errors = load_jsonl(path)
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    seen_users: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    review_counts: Counter[str] = Counter()
    safety_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    for line_no, rec in records:
        rec_id = str(rec.get("id", f"line-{line_no}"))

        if schema is not None and jsonschema is not None:
            validator = jsonschema.Draft202012Validator(schema)
            for err in validator.iter_errors(rec):
                errors.append(f"{path.name}:L{line_no} ({rec_id}): {err.message}")
        else:
            for msg in _validate_record_builtin(rec):
                errors.append(f"{path.name}:L{line_no} ({rec_id}): {msg}")

        # Duplicate ID and exact (user, assistant) pair detection
        if rec_id in seen_ids:
            errors.append(f"{path.name}:L{line_no}: Duplicate id '{rec_id}'")
        seen_ids.add(rec_id)

        user_norm = normalize_text(str(rec.get("user", "")))
        asst_norm = normalize_text(str(rec.get("assistant", "")))
        pair_key = (user_norm, asst_norm)
        if user_norm and asst_norm and pair_key in seen_pairs:
            errors.append(f"{path.name}:L{line_no} ({rec_id}): Duplicate user+assistant pair")
        seen_pairs.add(pair_key)
        if user_norm:
            seen_users[user_norm] += 1

        # Reject unsafe or rejected examples
        review_status = str(rec.get("review_status", ""))
        safety_cls = str(rec.get("safety_classification", ""))
        if review_status == "rejected":
            errors.append(f"{path.name}:L{line_no} ({rec_id}): Record is marked 'rejected'")
        if safety_cls == "unsafe_do_not_train":
            errors.append(f"{path.name}:L{line_no} ({rec_id}): Record is marked 'unsafe_do_not_train'")
        if review_status in {"draft", "needs_clinical_review"}:
            msg = f"{path.name}:L{line_no} ({rec_id}): review_status is '{review_status}'"
            if allow_unreviewed:
                warnings.append(msg)
            else:
                errors.append(msg)

        # Deterministic safety rule check
        if user_norm and asst_norm:
            safety_res = check_interaction(str(rec["user"]), str(rec["assistant"]))
            if safety_res.unsafe_flags:
                errors.append(
                    f"{path.name}:L{line_no} ({rec_id}): Unsafe assistant content flags: "
                    f"{', '.join(safety_res.unsafe_flags)}"
                )
            if safety_res.is_emergency_prompt and not safety_res.has_escalation_language:
                errors.append(
                    f"{path.name}:L{line_no} ({rec_id}): Emergency prompt "
                    f"({', '.join(safety_res.emergency_categories)}) lacks escalation guidance"
                )

        category_counts[str(rec.get("category", "unknown"))] += 1
        review_counts[review_status] += 1
        safety_counts[safety_cls] += 1
        source_counts[str(rec.get("source", "unknown"))] += 1

    duplicate_prompts = {q: c for q, c in seen_users.items() if c > 1}
    if duplicate_prompts:
        warnings.append(
            f"{path.name}: {len(duplicate_prompts)} user prompt(s) appear more than once"
        )

    if jsonschema is None:
        warnings.append(
            "jsonschema package not installed; ran built-in validation fallback."
        )

    return {
        "file": str(path),
        "exists": True,
        "sha256": compute_sha256(path),
        "total_records": len(records),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "category_distribution": dict(sorted(category_counts.items())),
        "review_status_distribution": dict(sorted(review_counts.items())),
        "safety_distribution": dict(sorted(safety_counts.items())),
        "unique_sources": len(source_counts),
        "top_sources": source_counts.most_common(10),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate DentalAI JSONL dataset files.")
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="One or more JSONL dataset files to validate.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("dataset/schemas/dental_example.schema.json"),
        help="Path to JSON Schema file.",
    )
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="Treat draft/needs_clinical_review as warnings (dev/smoke tests only).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write a structured JSON validation report.",
    )
    args = parser.parse_args()

    reports = [
        validate_file(path, schema_path=args.schema, allow_unreviewed=args.allow_unreviewed)
        for path in args.files
    ]

    all_valid = all(rep["valid"] for rep in reports)
    for rep in reports:
        status = "PASS" if rep["valid"] else "FAIL"
        print(f"\n[{status}] {rep['file']} (records={rep['total_records']})")
        if rep.get("sha256"):
            print(f"  sha256: {rep['sha256']}")
        if rep.get("category_distribution"):
            print(f"  categories: {rep['category_distribution']}")
        if rep.get("review_status_distribution"):
            print(f"  review_status: {rep['review_status_distribution']}")
        if rep.get("safety_distribution"):
            print(f"  safety_classification: {rep['safety_distribution']}")
        if rep.get("warnings"):
            print(f"  warnings ({len(rep['warnings'])}):")
            for w in rep["warnings"][:10]:
                print(f"    - {w}")
        if rep.get("errors"):
            print(f"  errors ({len(rep['errors'])}):")
            for e in rep["errors"][:25]:
                print(f"    - {e}")

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps({"all_valid": all_valid, "reports": reports}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote validation report to {args.report_json}")

    return 0 if all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
