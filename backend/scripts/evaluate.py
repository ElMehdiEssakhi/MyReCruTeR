"""Offline evaluation harness (separate from the API).

Scores a chosen extractor + parser against ground-truth JSON that uses the same
keys as the existing benchmark. It never prints CV values or extracted text.

Synthetic folders are always labelled REGRESSION, never accuracy. Real folders
are scored only for files that have a ground-truth JSON; if none are labelled,
only populated-field and needs-review rates are reported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow running ``python scripts/evaluate.py`` from backend/.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.contracts.registry import build_extractor, build_parser  # noqa: E402
from app.schemas.cv import CV  # noqa: E402
from app.services.pipeline import (  # noqa: E402
    normalise_extraction,
    normalise_parse,
)

IGNORED_KEYS = {
    "id",
    "lang",
    "labels",
    "date_style",
    "incomplete",
    "_evaluation",
}
SCALARS = (str, int, float, bool, type(None))


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a CV/GT document into leaf paths.

    Lists of scalars stay as one leaf so skills/bullets can be compared as sets.
    Lists of objects are indexed. Empty dicts disappear; empty lists remain a
    leaf (an empty list is a meaningful ground-truth value).
    """
    leaves: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if key in IGNORED_KEYS:
                continue
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict) and not item:
                continue
            leaves.update(flatten(item, path))
        return leaves
    if isinstance(value, list):
        if not value or all(isinstance(item, SCALARS) for item in value):
            leaves[prefix] = value
            return leaves
        for index, item in enumerate(value):
            leaves.update(flatten(item, f"{prefix}[{index}]"))
        return leaves
    if prefix:
        leaves[prefix] = value
    return leaves


def normalise(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, list):
        return tuple(sorted((normalise(item) for item in value), key=repr))
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return value


def predicted_value(
    field: str, predicted: dict[str, Any], cv_dict: dict[str, Any]
) -> Any:
    """Resolve a ground-truth path against the new schema.

    Only the documented compatibility aliases are bridged: the benchmark's
    ``identity.phone`` and its ``certifications`` list of strings.
    """
    if field in predicted:
        return predicted[field]
    if field == "identity.phone":
        for alias in ("identity.phone_raw", "identity.phone_e164"):
            if predicted.get(alias):
                return predicted[alias]
    if field == "certifications":
        certifications = cv_dict.get("certifications") or []
        if isinstance(certifications, list):
            return [
                item.get("name", "") if isinstance(item, dict) else item
                for item in certifications
            ]
    return ""


def _populated(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _gt_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(root.rglob("*.json")):
        index.setdefault(path.stem, path)
    return index


def _documents(folder: Path):
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )


def evaluate(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"Folder not found: {folder}", file=sys.stderr)
        return 2

    gt_root = Path(args.ground_truth) if args.ground_truth else folder
    gt_index = _gt_index(gt_root) if gt_root.is_dir() else {}

    extractor = build_extractor(args.extractor)
    parser = build_parser(args.parser)

    files = _documents(folder)
    if args.limit is not None:
        files = files[: args.limit]

    counters = {
        "files_seen": len(files),
        "non_pdf_skipped": 0,
        "extraction_failed": 0,
        "short_text": 0,
        "parser_failed": 0,
        "parsed": 0,
        "scored": 0,
    }
    per_field: dict[str, dict[str, int]] = defaultdict(
        lambda: {"matched": 0, "scored": 0}
    )
    populated_rates: list[float] = []
    review_docs = 0
    schema_leaves = len(flatten(CV().to_dict()))

    for path in files:
        if path.suffix.lower() != ".pdf":
            counters["non_pdf_skipped"] += 1
            continue
        try:
            extracted = extractor.extract(path.read_bytes())
            text, _method, warnings = normalise_extraction(extracted)
        except Exception:
            counters["extraction_failed"] += 1
            continue
        if "empty_or_short_text" in warnings or not text.strip():
            counters["short_text"] += 1
            continue
        try:
            raw = parser.parse(text)
            cv, meta, _ = normalise_parse(parser, raw)
        except Exception:
            counters["parser_failed"] += 1
            continue

        counters["parsed"] += 1
        cv_dict = cv.to_dict()
        if meta.needs_review:
            review_docs += 1

        predicted = flatten(cv_dict)
        populated = sum(1 for value in predicted.values() if _populated(value))
        populated_rates.append(populated / schema_leaves if schema_leaves else 0.0)

        gt_path = gt_index.get(path.stem)
        if gt_path is None:
            continue
        try:
            gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        gt_leaves = flatten(gt_data)
        if not gt_leaves:
            continue
        counters["scored"] += 1
        for field, expected in gt_leaves.items():
            actual = predicted_value(field, predicted, cv_dict)
            per_field[field]["scored"] += 1
            if normalise(actual) == normalise(expected):
                per_field[field]["matched"] += 1

    label = (
        "REGRESSION (synthetic fixtures; not accuracy)"
        if args.kind == "synthetic"
        else "REAL CVs (labelled subset only; not accuracy)"
    )
    print(label)
    print(
        "files={files_seen} parsed={parsed} scored={scored} "
        "short_text={short_text} extraction_failed={extraction_failed} "
        "parser_failed={parser_failed} non_pdf_skipped={non_pdf_skipped}".format(
            **counters
        )
    )

    if args.kind == "real" and counters["scored"] == 0:
        print(
            "No ground-truth files matched this folder; reporting only "
            "populated-field and needs-review rates."
        )

    if populated_rates:
        average = sum(populated_rates) / len(populated_rates)
        print(f"populated_field_rate={average:.4f} ({len(populated_rates)} docs)")
    if counters["parsed"]:
        print(
            f"needs_review_rate={review_docs / counters['parsed']:.4f} "
            f"({review_docs}/{counters['parsed']} docs)"
        )

    field_output: dict[str, dict[str, Any]] = {}
    if counters["scored"]:
        print("per-field (only keys present in ground truth):")
        for field in sorted(per_field):
            stats = per_field[field]
            rate = (
                stats["matched"] / stats["scored"] if stats["scored"] else 0.0
            )
            field_output[field] = {
                "matched": stats["matched"],
                "scored": stats["scored"],
                "rate": round(rate, 4),
            }
            print(
                f"  {field}: {stats['matched']}/{stats['scored']} ({rate:.2%})"
            )
        total_scored = sum(item["scored"] for item in per_field.values())
        total_matched = sum(item["matched"] for item in per_field.values())
        if total_scored:
            print(
                f"overall_field_match={total_matched}/{total_scored} "
                f"({total_matched / total_scored:.2%})"
            )

    if args.out:
        output = {
            "kind": args.kind,
            "label": label,
            "extractor": {"name": extractor.name, "version": extractor.version},
            "parser": {"name": parser.name, "version": parser.version},
            "counters": counters,
            "populated_field_rate": (
                sum(populated_rates) / len(populated_rates)
                if populated_rates
                else None
            ),
            "needs_review_rate": (
                review_docs / counters["parsed"] if counters["parsed"] else None
            ),
            "per_field": field_output,
        }
        output_path = Path(args.out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {output_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluate")
    parser.add_argument(
        "--folder",
        default=os.environ.get("REAL_CV_DIR") or None,
        help="folder of PDFs (defaults to REAL_CV_DIR)",
    )
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="folder with <stem>.json ground truth (defaults to --folder)",
    )
    parser.add_argument(
        "--kind", choices=["synthetic", "real"], required=True
    )
    parser.add_argument("--extractor", default="pymupdf_router")
    parser.add_argument("--parser", default="regex_basic")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="optional JSON output")
    args = parser.parse_args(argv)
    if not args.folder:
        parser.error("--folder is required when REAL_CV_DIR is not set")
    return evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
