"""Field-level evaluation for parsed job offers against hand-labelled JSON.

This is intentionally independent from the parser: gold files are plain JSON and
the evaluator never imports parser internals beyond ``parse_offer``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from embedding.offer_parse import parse_offer
from embedding.offers import SkillDictionary, fold

SCALAR_FIELDS = (
    "title",
    "company",
    "location",
    "contract",
    "seniority",
    "remote",
    "salary",
)
YEAR_FIELDS = ("min_years", "max_years", "ambiguous", "negated")
EDUCATION_FIELDS = ("level_min", "level_max", "ambiguous", "in_progress")
SKILL_FIELDS = ("required", "preferred", "unknown", "other")


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", fold("" if value is None else str(value))).strip()


def _norm_salary(value: Any) -> str:
    return re.sub(r"\s+", "", _norm(value))


def _accuracy(correct: int, total: int) -> float:
    return 1.0 if total == 0 else correct / total


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _set_metrics(gold: Iterable[Any], pred: Iterable[Any]) -> dict[str, float | int]:
    gold_set = {_norm(item) for item in gold if _norm(item)}
    pred_set = {_norm(item) for item in pred if _norm(item)}
    true_positives = len(gold_set & pred_set)
    precision = (
        true_positives / len(pred_set) if pred_set else (1.0 if not gold_set else 0.0)
    )
    recall = (
        true_positives / len(gold_set) if gold_set else (1.0 if not pred_set else 0.0)
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": true_positives,
        "gold": len(gold_set),
        "pred": len(pred_set),
    }


def _scalar_correct(gold: dict[str, Any], pred: dict[str, Any], field: str) -> bool:
    if field == "salary":
        return _norm_salary(gold.get(field)) == _norm_salary(pred.get(field))
    return _norm(gold.get(field)) == _norm(pred.get(field))


def _years_correct(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, bool]:
    gold_years = gold.get("experience", {})
    pred_years = pred.get("experience", {})
    pred_evidence = pred.get("evidence", {}).get("years", {})
    result = {
        "min_years": gold_years.get("min_years") == pred_years.get("min_years"),
        "max_years": gold_years.get("max_years") == pred_years.get("max_years"),
    }
    for flag in ("ambiguous", "negated"):
        result[flag] = bool(gold_years.get(flag, False)) == bool(
            pred_evidence.get(flag, pred_years.get(flag, False))
        )
    return result


def _education_correct(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, bool]:
    gold_education = gold.get("education_level", {})
    pred_education = pred.get("education_level", {})
    pred_evidence = pred.get("evidence", {}).get("education", {})
    result = {
        "level_min": _norm(gold_education.get("min")) == _norm(pred_education.get("min")),
        "level_max": _norm(gold_education.get("max")) == _norm(pred_education.get("max")),
    }
    for flag in ("ambiguous", "in_progress"):
        result[flag] = bool(gold_education.get(flag, False)) == bool(
            pred_evidence.get(flag, pred_education.get(flag, False))
        )
    return result


def _language_map(item: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for language in item.get("languages", []):
        if isinstance(language, str):
            entry = {
                "language": language,
                "level": "",
                "level_source": "",
                "requirement": "unspecified",
            }
        else:
            entry = language
        name = _norm(entry.get("language"))
        if name:
            result[name] = entry
    return result


def _language_correct(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    gold_languages = _language_map(gold)
    pred_languages = _language_map(pred)
    names = set(gold_languages) | set(pred_languages)
    level_correct = 0
    source_correct = 0
    requirement_correct = 0
    for name in names:
        gold_entry = gold_languages.get(name, {})
        pred_entry = pred_languages.get(name, {})
        level_correct += _norm(gold_entry.get("level")) == _norm(pred_entry.get("level"))
        source_correct += _norm(gold_entry.get("level_source")) == _norm(
            pred_entry.get("level_source")
        )
        gold_requirement = _norm(gold_entry.get("requirement") or "unspecified")
        pred_requirement = _norm(pred_entry.get("requirement") or "unspecified")
        requirement_correct += gold_requirement == pred_requirement
    return {
        "language": _set_metrics(gold_languages.keys(), pred_languages.keys()),
        "level": _accuracy(level_correct, len(names)),
        "level_source": _accuracy(source_correct, len(names)),
        "requirement": _accuracy(requirement_correct, len(names)),
    }


def _skill_metrics(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    return {
        "required": _set_metrics(
            gold.get("required_skills", []), pred.get("required_skills", [])
        ),
        "preferred": _set_metrics(
            gold.get("preferred_skills", []), pred.get("preferred_skills", [])
        ),
        "unknown": _set_metrics(
            gold.get("unknown_skills", []), pred.get("unknown_skills", [])
        ),
        "other": _set_metrics(
            gold.get("other_skills", []), pred.get("other_skills", [])
        ),
    }


def _unknown_rate(item: dict[str, Any]) -> float:
    required = {_norm(skill) for skill in item.get("required_skills", []) if _norm(skill)}
    preferred = {_norm(skill) for skill in item.get("preferred_skills", []) if _norm(skill)}
    unknown = {_norm(skill) for skill in item.get("unknown_skills", []) if _norm(skill)}
    total = len(required | preferred | unknown)
    return len(unknown) / total if total else 0.0


def _responsibilities(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    gold_items = [_norm(item) for item in gold.get("responsibilities", []) if _norm(item)]
    pred_items = [_norm(item) for item in pred.get("responsibilities", []) if _norm(item)]
    gold_set = set(gold_items)
    pred_set = set(pred_items)
    union = gold_set | pred_set
    return {
        "exact": gold_items == pred_items,
        "jaccard": len(gold_set & pred_set) / len(union) if union else 1.0,
    }


def evaluate(
    gold_dir: str | Path,
    ads_dir: str | Path,
    *,
    dictionary: SkillDictionary | None = None,
) -> dict[str, Any]:
    dictionary = dictionary or SkillDictionary.load()
    gold_dir = Path(gold_dir)
    ads_dir = Path(ads_dir)

    rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for gold_path in sorted(gold_dir.glob("*.json")):
        stem = gold_path.stem
        ad_path = ads_dir / f"{stem}.txt"
        if not ad_path.exists():
            raise FileNotFoundError(f"No ad for gold file {gold_path}: expected {ad_path}")
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        pred = parse_offer(
            ad_path.read_text(encoding="utf-8"),
            offer_id=stem,
            dictionary=dictionary,
        ).to_dict()
        rows.append((stem, gold, pred))

    if not rows:
        raise FileNotFoundError(f"No gold JSON files in {gold_dir}")

    scalar_counts = {field: 0 for field in SCALAR_FIELDS}
    year_counts = {field: 0 for field in YEAR_FIELDS}
    education_counts = {field: 0 for field in EDUCATION_FIELDS}
    skill_scores = {field: [] for field in SKILL_FIELDS}
    language_scores = {"precision": [], "recall": [], "f1": []}
    language_level = []
    language_source = []
    language_requirement = []
    gold_unknown_rates = []
    pred_unknown_rates = []
    responsibility_exact = 0
    responsibility_jaccard = []
    per_offer = []

    for stem, gold, pred in rows:
        scalars = {
            field: _scalar_correct(gold, pred, field) for field in SCALAR_FIELDS
        }
        for field, correct in scalars.items():
            scalar_counts[field] += int(correct)

        years = _years_correct(gold, pred)
        for field, correct in years.items():
            year_counts[field] += int(correct)

        education = _education_correct(gold, pred)
        for field, correct in education.items():
            education_counts[field] += int(correct)

        languages = _language_correct(gold, pred)
        for key in ("precision", "recall", "f1"):
            language_scores[key].append(languages["language"][key])
        language_level.append(languages["level"])
        language_source.append(languages["level_source"])
        language_requirement.append(languages["requirement"])

        skills = _skill_metrics(gold, pred)
        for field in SKILL_FIELDS:
            skill_scores[field].append(skills[field])

        gold_unknown_rates.append(_unknown_rate(gold))
        pred_unknown_rates.append(_unknown_rate(pred))

        responsibilities = _responsibilities(gold, pred)
        responsibility_exact += int(responsibilities["exact"])
        responsibility_jaccard.append(responsibilities["jaccard"])

        per_offer.append(
            {
                "id": gold.get("id", stem),
                "scalars": scalars,
                "years": years,
                "education": education,
                "languages": languages,
                "skills": skills,
                "unknown_rate": {
                    "gold": gold_unknown_rates[-1],
                    "pred": pred_unknown_rates[-1],
                },
                "responsibilities": responsibilities,
            }
        )

    n = len(rows)
    return {
        "n": n,
        "scalars": {
            field: {"correct": count, "accuracy": count / n}
            for field, count in scalar_counts.items()
        },
        "years": {
            field: {"correct": count, "accuracy": count / n}
            for field, count in year_counts.items()
        },
        "education": {
            field: {"correct": count, "accuracy": count / n}
            for field, count in education_counts.items()
        },
        "languages": {
            "language": {
                key: _mean(language_scores[key])
                for key in ("precision", "recall", "f1")
            },
            "level": _mean(language_level),
            "level_source": _mean(language_source),
            "requirement": _mean(language_requirement),
        },
        "skills": {
            field: {
                key: _mean(score[key] for score in scores)
                for key in ("precision", "recall", "f1")
            }
            for field, scores in skill_scores.items()
        },
        "unknown_rate": {
            "gold": _mean(gold_unknown_rates),
            "pred": _mean(pred_unknown_rates),
        },
        "responsibilities": {
            "exact": responsibility_exact,
            "accuracy": responsibility_exact / n,
            "mean_jaccard": _mean(responsibility_jaccard),
        },
        "per_offer": per_offer,
    }


def print_summary(summary: dict[str, Any]) -> None:
    n = summary["n"]
    print(f"Offers: {n} (draft labels, synthetic smoke test)")
    print("Fields:")
    for field, data in summary["scalars"].items():
        print(f"  {field:12s} {data['correct']}/{n}  {data['accuracy']:.3f}")
    print("Years:")
    for field, data in summary["years"].items():
        print(f"  {field:12s} {data['correct']}/{n}  {data['accuracy']:.3f}")
    print("Education:")
    for field, data in summary["education"].items():
        print(f"  {field:12s} {data['correct']}/{n}  {data['accuracy']:.3f}")
    print("Languages:")
    language = summary["languages"]["language"]
    print(
        f"  language      P {language['precision']:.3f} "
        f"R {language['recall']:.3f} F1 {language['f1']:.3f}"
    )
    print(f"  level         {summary['languages']['level']:.3f}")
    print(f"  level_source  {summary['languages']['level_source']:.3f}")
    print(f"  requirement   {summary['languages']['requirement']:.3f}")
    print("Skills (macro):")
    for field, data in summary["skills"].items():
        print(
            f"  {field:10s} P {data['precision']:.3f} "
            f"R {data['recall']:.3f} F1 {data['f1']:.3f}"
        )
    print(
        "Unknown rate: "
        f"gold {summary['unknown_rate']['gold']:.3f} "
        f"pred {summary['unknown_rate']['pred']:.3f}"
    )
    print(
        "Responsibilities: "
        f"exact {summary['responsibilities']['exact']}/{n} "
        f"mean Jaccard {summary['responsibilities']['mean_jaccard']:.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold",
        default="embedding/data/ads/synthetic/gold",
        help="directory of hand-labelled JSON files",
    )
    parser.add_argument(
        "--ads",
        default="embedding/data/ads/synthetic",
        help="directory of raw ad .txt files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print the full result as JSON",
    )
    args = parser.parse_args(argv)
    summary = evaluate(args.gold, args.ads)
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
