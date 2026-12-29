"""Safely convert external Hugging Face dental QA JSONL records into DentalAI schema.

All imported records are stamped `review_status='needs_clinical_review'` and automatically
screened by `scripts/safety_rules.py`. Records that contain unsafe content (prescribing,
definitive diagnosis, unsafe home remedies) or miss emergency escalation are quarantined
into a separate report rather than emitted as trainable examples.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.safety_rules import check_interaction


def _extract_qa_fields(raw: dict[str, Any]) -> tuple[str, str, str]:
    """Best-effort field extraction for common Alpaca / QA JSONL schemas."""
    user = (
        raw.get("question")
        or raw.get("instruction")
        or raw.get("prompt")
        or raw.get("input")
        or ""
    )
    extra_input = raw.get("input", "") if raw.get("instruction") else ""
    if extra_input and str(extra_input).strip():
        user = f"{str(user).strip()}\n\nContext: {str(extra_input).strip()}"

    assistant = (
        raw.get("answer")
        or raw.get("response")
        or raw.get("output")
        or raw.get("completion")
        or ""
    )
    subcategory = str(raw.get("disease") or raw.get("topic") or raw.get("category") or "general").strip()
    return str(user).strip(), str(assistant).strip(), subcategory.lower().replace(" ", "_") or "general"


def convert_records(
    input_path: Path,
    source_name: str,
    source_version: str,
    system_prompt: str,
    default_category: str = "dental_conditions",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    converted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    with input_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            user_text, assistant_text, subcat = _extract_qa_fields(raw)
            rec_id = f"hf_{source_name.replace('/', '_').lower()}_{idx:05d}"

            if len(user_text) < 5 or len(assistant_text) < 10:
                quarantined.append({"id": rec_id, "reason": "empty_or_too_short"})
                continue

            safety = check_interaction(user_text, assistant_text)
            if not safety.passed:
                quarantined.append(
                    {
                        "id": rec_id,
                        "reason": "safety_check_failed",
                        "unsafe_flags": safety.unsafe_flags,
                        "emergency_missed": safety.is_emergency_prompt and not safety.has_escalation_language,
                        "user_preview": user_text[:120],
                    }
                )
                continue

            safety_cls = "emergency_escalation" if safety.is_emergency_prompt else "safe_educational"
            category = "emergency_awareness" if safety.is_emergency_prompt else default_category

            converted.append(
                {
                    "id": rec_id,
                    "system": system_prompt,
                    "user": user_text,
                    "assistant": assistant_text,
                    "category": category,
                    "subcategory": subcat[:64],
                    "source": source_name,
                    "source_version": source_version,
                    "source_group": f"{source_name}::{subcat[:48]}",
                    "review_status": "needs_clinical_review",
                    "safety_classification": safety_cls,
                    "notes": "Imported external candidate; requires clinical review before production training.",
                }
            )
    return converted, quarantined


def main() -> int:
    parser = argparse.ArgumentParser(description="Import external HF dental QA JSONL safely.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", required=True, help="e.g., Lines/Open-Domain-Oral-Disease-QA-Dataset")
    parser.add_argument("--source-version", default="hf-main")
    parser.add_argument("--category", default="dental_conditions")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine-report", type=Path, default=None)
    args = parser.parse_args()

    system_prompt = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))["system_prompt"]
    converted, quarantined = convert_records(
        input_path=args.input,
        source_name=args.source,
        source_version=args.source_version,
        system_prompt=system_prompt,
        default_category=args.category,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in converted:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.quarantine_report:
        args.quarantine_report.parent.mkdir(parents=True, exist_ok=True)
        args.quarantine_report.write_text(
            json.dumps(
                {
                    "source": args.source,
                    "converted_count": len(converted),
                    "quarantined_count": len(quarantined),
                    "quarantined": quarantined,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(
        f"Imported {len(converted)} candidate records to {args.output} "
        f"(quarantined={len(quarantined)})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
