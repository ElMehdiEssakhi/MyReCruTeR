"""Score offer parsers against labelled ads in ``backend/eval_cases``.

Each case is a directory with ``ad.txt`` (raw ad text) and
``expected.json`` (only the fields to score). Optional keys:

* ``_parser``: ``"regex"`` or ``"hybrid"`` (default ``"regex"``);
  ``--parser`` on the command line overrides every case.
* scalar fields (``title``, ``company``, ``location``, ``contract``,
  ``remote``, ``seniority``, ``seniority_inferred``): exact match after
  the parsers' own ``fold`` normalisation;
* ``salary_contains``: every substring must appear in the salary;
* ``experience`` / ``education_level``: subset of keys must match;
* ``contract_terms``: exact list;
* ``languages``: exact set of ``{language, requirement}`` pairs;
* ``required_skills`` / ``preferred_skills`` / ``other_skills`` /
  ``unknown_skills``: exact sets, reported with precision/recall.

Dictionaries come from the configured database, exactly as in
production. ``--synthetic-report`` additionally parses the prototype
ads in ``embedding/data/ads/synthetic`` deterministically and prints a
compact summary (unlabelled, so no score).

Exit code is 1 when any scored field mismatches.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.config import Settings  # noqa: E402
from app.parsers._offer_norm import fold  # noqa: E402
from app.parsers.offer_hybrid import build_offer_parser  # noqa: E402
from app.parsers.offer_parser import DeterministicOfferParser  # noqa: E402
from app.services.offers import load_degree_rows, load_skill_dictionary  # noqa: E402

SCALAR_FIELDS = (
    "title",
    "company",
    "location",
    "contract",
    "remote",
    "seniority",
    "seniority_inferred",
)
SKILL_FIELDS = ("required_skills", "preferred_skills", "other_skills", "unknown_skills")


def _load_context():
    settings = Settings()
    engine = create_engine(settings.database_url)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as session:
        dictionary, _ids = load_skill_dictionary(session)
        degree_rows = load_degree_rows(session)
    return settings, dictionary, degree_rows


def _parser_for(mode: str, settings: Settings, capture_raw: bool):
    if mode == "hybrid":
        return build_offer_parser(
            "offer_hybrid",
            model=settings.offer_model or settings.parser_model,
            base_url=settings.ollama_base_url,
            capture_raw=capture_raw,
        )
    return DeterministicOfferParser()


def _score_case(expected: dict, offer: dict) -> tuple[list[str], dict]:
    """Return (mismatches, stats) for one case."""
    mismatches: list[str] = []
    stats = {"scalar_ok": 0, "scalar_total": 0, "skills": {}}

    for field in SCALAR_FIELDS:
        if field not in expected:
            continue
        stats["scalar_total"] += 1
        actual = str(offer.get(field) or "")
        wanted = str(expected[field] or "")
        if fold(actual) == fold(wanted):
            stats["scalar_ok"] += 1
        else:
            mismatches.append(f"{field}: expected {wanted!r}, got {actual!r}")

    if "salary_contains" in expected:
        salary = str(offer.get("salary") or "")
        for needle in expected["salary_contains"]:
            stats["scalar_total"] += 1
            if str(needle) in salary:
                stats["scalar_ok"] += 1
            else:
                mismatches.append(f"salary: expected to contain {needle!r}, got {salary!r}")

    if "experience" in expected:
        actual_exp = offer.get("experience") or {}
        for key, wanted in expected["experience"].items():
            stats["scalar_total"] += 1
            if actual_exp.get(key) == wanted:
                stats["scalar_ok"] += 1
            else:
                mismatches.append(f"experience.{key}: expected {wanted!r}, got {actual_exp.get(key)!r}")

    if "education_level" in expected:
        actual_level = offer.get("education_level") or {}
        for key, wanted in expected["education_level"].items():
            stats["scalar_total"] += 1
            if actual_level.get(key) == wanted:
                stats["scalar_ok"] += 1
            else:
                mismatches.append(f"education_level.{key}: expected {wanted!r}, got {actual_level.get(key)!r}")

    if "contract_terms" in expected:
        stats["scalar_total"] += 1
        actual_terms = list(offer.get("contract_terms") or [])
        if actual_terms == list(expected["contract_terms"]):
            stats["scalar_ok"] += 1
        else:
            mismatches.append(
                f"contract_terms: expected {expected['contract_terms']!r}, got {actual_terms!r}"
            )

    if "languages" in expected:
        stats["scalar_total"] += 1
        wanted_langs = {
            (item.get("language", ""), item.get("requirement", "unspecified"))
            for item in expected["languages"]
        }
        actual_langs = {
            (item.get("language", ""), item.get("requirement", "unspecified"))
            for item in (offer.get("languages") or [])
        }
        if actual_langs == wanted_langs:
            stats["scalar_ok"] += 1
        else:
            mismatches.append(f"languages: expected {sorted(wanted_langs)!r}, got {sorted(actual_langs)!r}")

    for field in SKILL_FIELDS:
        if field not in expected:
            continue
        wanted_set = set(expected[field])
        actual_set = set(offer.get(field) or [])
        correct = len(wanted_set & actual_set)
        stats["skills"][field] = {
            "correct": correct,
            "wanted": len(wanted_set),
            "actual": len(actual_set),
        }
        if wanted_set != actual_set:
            missing = sorted(wanted_set - actual_set)
            extra = sorted(actual_set - wanted_set)
            mismatches.append(
                f"{field}: missing={missing} extra={extra}"
            )
    return mismatches, stats


def _prf(stats_skills: dict) -> str:
    parts = []
    for field, item in stats_skills.items():
        precision = item["correct"] / item["actual"] if item["actual"] else 0.0
        recall = item["correct"] / item["wanted"] if item["wanted"] else 0.0
        parts.append(f"{field}: P={precision:.2f} R={recall:.2f} ({item['correct']}/{item['wanted']})")
    return "; ".join(parts)


def run_cases(cases_dir: Path, parser_override: str | None, capture_raw: bool) -> int:
    settings, dictionary, degree_rows = _load_context()
    case_dirs = sorted(p for p in cases_dir.iterdir() if p.is_dir()) if cases_dir.exists() else []
    if not case_dirs:
        print(f"no cases found in {cases_dir}", file=sys.stderr)
        return 2

    total_ok = 0
    total_fields = 0
    aggregate_skills: dict[str, dict[str, int]] = {}
    failures = 0

    for case_dir in case_dirs:
        ad_path = case_dir / "ad.txt"
        expected_path = case_dir / "expected.json"
        if not ad_path.exists() or not expected_path.exists():
            continue
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        mode = parser_override or str(expected.get("_parser") or "regex")
        parser = _parser_for(mode, settings, capture_raw)
        result = parser.parse(
            ad_path.read_text(encoding="utf-8"),
            dictionary=dictionary,
            degree_rows=degree_rows,
        )
        offer = result["offer"]
        mismatches, stats = _score_case(expected, offer)
        total_ok += stats["scalar_ok"]
        total_fields += stats["scalar_total"]
        for field, item in stats["skills"].items():
            agg = aggregate_skills.setdefault(field, {"correct": 0, "wanted": 0, "actual": 0})
            for key in ("correct", "wanted", "actual"):
                agg[key] += item[key]
        status = "PASS" if not mismatches else "FAIL"
        if mismatches:
            failures += 1
        print(f"[{status}] {case_dir.name} (parser={mode})")
        if mismatches:
            for mismatch in mismatches:
                print(f"  - {mismatch}")
        if stats["skills"]:
            print(f"  skills: {_prf(stats['skills'])}")
        needs_review = result["meta"].get("needs_review") or []
        if needs_review:
            print(f"  needs_review: {needs_review}")

    accuracy = (total_ok / total_fields) if total_fields else 0.0
    print(f"\nfield accuracy: {total_ok}/{total_fields} ({accuracy:.2f})")
    if aggregate_skills:
        print(f"skill totals: {_prf(aggregate_skills)}")
    print(f"cases with mismatches: {failures}")
    return 1 if failures else 0


def synthetic_report() -> int:
    _settings, dictionary, degree_rows = _load_context()
    ads_dir = REPO_ROOT / "embedding" / "data" / "ads" / "synthetic"
    parser = DeterministicOfferParser()
    for ad_path in sorted(ads_dir.glob("synth_*.txt")):
        result = parser.parse(
            ad_path.read_text(encoding="utf-8"),
            dictionary=dictionary,
            degree_rows=degree_rows,
        )
        offer = result["offer"]
        print(
            f"{ad_path.name}: title={offer['title']!r} remote={offer['remote']!r} "
            f"required={offer['required_skills']} preferred={offer['preferred_skills']} "
            f"unknown={offer['unknown_skills']}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, default=BACKEND_ROOT / "eval_cases")
    parser.add_argument(
        "--parser",
        choices=("regex", "hybrid"),
        default=None,
        help="override every case's _parser mode",
    )
    parser.add_argument("--capture-raw", action="store_true", help="keep meta.llm_raw (hybrid)")
    parser.add_argument(
        "--synthetic-report",
        action="store_true",
        help="also summarise embedding/data/ads/synthetic ads (unlabelled)",
    )
    args = parser.parse_args()
    code = run_cases(args.cases_dir, args.parser, args.capture_raw)
    if args.synthetic_report:
        synthetic_report()
    return code


if __name__ == "__main__":
    sys.exit(main())
