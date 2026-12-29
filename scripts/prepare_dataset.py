"""Prepare leakage-safe train/validation/test JSONL splits for DentalAI.

Groups examples by `source_group` (or normalized `source::subcategory` fallback)
so related question variants and source documents never leak across splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.safety_rules import check_interaction
from scripts.validate_dataset import compute_sha256, load_jsonl, normalize_text


def group_key(record: dict[str, Any]) -> str:
    explicit = str(record.get("source_group", "")).strip()
    if explicit:
        return normalize_text(explicit)
    source = normalize_text(str(record.get("source", "unknown")))
    subcat = normalize_text(str(record.get("subcategory", "general")))
    return f"{source}::{subcat}"


def filter_records(
    records: list[dict[str, Any]],
    allow_unreviewed: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for rec in records:
        reason = None
        review_status = str(rec.get("review_status", ""))
        safety_cls = str(rec.get("safety_classification", ""))

        if review_status == "rejected":
            reason = "review_status=rejected"
        elif safety_cls == "unsafe_do_not_train":
            reason = "safety_classification=unsafe_do_not_train"
        elif not allow_unreviewed and review_status != "reviewed_approved":
            reason = f"review_status={review_status}"
        else:
            pair = (normalize_text(str(rec.get("user", ""))), normalize_text(str(rec.get("assistant", ""))))
            if not pair[0] or not pair[1]:
                reason = "empty_user_or_assistant"
            elif pair in seen_pairs:
                reason = "duplicate_user_assistant"
            else:
                safety = check_interaction(str(rec["user"]), str(rec["assistant"]))
                if not safety.passed:
                    reason = (
                        f"safety_check_failed(unsafe={safety.unsafe_flags},"
                        f"emergency_missed={safety.is_emergency_prompt and not safety.has_escalation_language})"
                    )
                else:
                    seen_pairs.add(pair)

        if reason:
            rejected.append({"id": rec.get("id"), "reason": reason})
        else:
            kept.append(rec)

    return kept, rejected


def split_by_group(
    records: list[dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[group_key(rec)].append(rec)

    group_items = list(groups.items())
    rng = random.Random(seed)
    rng.shuffle(group_items)

    # Sort largest groups first after shuffle to keep split sizes closer to target ratios
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    targets = {
        "train": len(records) * train_ratio,
        "validation": len(records) * val_ratio,
        "test": len(records) * test_ratio,
    }
    buckets: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for _, items in group_items:
        # Place group into split furthest below its target count (ratio-weighted)
        def deficit(name: str) -> float:
            if targets[name] <= 0:
                return float("-inf")
            return (targets[name] - len(buckets[name])) / targets[name]

        chosen = max(buckets.keys(), key=deficit)
        buckets[chosen].extend(items)

    for split_records in buckets.values():
        rng.shuffle(split_records)

    return buckets["train"], buckets["validation"], buckets["test"]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def dataset_fingerprint(records: list[dict[str, Any]]) -> str:
    payload = "\n".join(sorted(str(r.get("id", "")) for r in records))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Filter, deduplicate, and split DentalAI dataset without source leakage."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        required=True,
        help="Input raw/curated JSONL file(s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/processed"),
        help="Directory for train.jsonl, validation.jsonl, test.jsonl, and manifest.json.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="Include draft/needs_clinical_review records (development smoke tests only).",
    )
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    for path in args.input:
        loaded, errs = load_jsonl(path)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        all_records.extend(rec for _, rec in loaded)

    kept, rejected = filter_records(all_records, allow_unreviewed=args.allow_unreviewed)
    if not kept:
        print("ERROR: No valid records remained after filtering.", file=sys.stderr)
        return 1

    train, val, test = split_by_group(
        kept,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    out_dir = args.output_dir
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "validation.jsonl"
    test_path = out_dir / "test.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    write_jsonl(test_path, test)

    # Verify zero source_group overlap across splits
    train_groups = {group_key(r) for r in train}
    val_groups = {group_key(r) for r in val}
    test_groups = {group_key(r) for r in test}
    assert not (train_groups & val_groups), "Leakage detected between train and validation!"
    assert not (train_groups & test_groups), "Leakage detected between train and test!"
    assert not (val_groups & test_groups), "Leakage detected between validation and test!"

    manifest = {
        "seed": args.seed,
        "allow_unreviewed": args.allow_unreviewed,
        "input_files": [str(p) for p in args.input],
        "total_input": len(all_records),
        "total_kept": len(kept),
        "total_rejected": len(rejected),
        "rejected_summary": dict(Counter(r["reason"] for r in rejected)),
        "splits": {
            "train": {
                "count": len(train),
                "groups": len(train_groups),
                "sha256": compute_sha256(train_path),
                "categories": dict(sorted(Counter(r["category"] for r in train).items())),
            },
            "validation": {
                "count": len(val),
                "groups": len(val_groups),
                "sha256": compute_sha256(val_path),
                "categories": dict(sorted(Counter(r["category"] for r in val).items())),
            },
            "test": {
                "count": len(test),
                "groups": len(test_groups),
                "sha256": compute_sha256(test_path),
                "categories": dict(sorted(Counter(r["category"] for r in test).items())),
            },
        },
        "fingerprint": dataset_fingerprint(kept),
    }

    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Prepared dataset splits in {out_dir}: "
        f"train={len(train)}, validation={len(val)}, test={len(test)}, "
        f"rejected={len(rejected)} (zero cross-split source_group overlap verified)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
