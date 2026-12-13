"""Benchmark / batch runner for the hybrid parser.

    python -m hybrid                          # llm_parse/benchmark/texts + gold
    python -m hybrid --no-llm                 # regex-only smoke test
    python -m hybrid --limit 2 --model gemma3:1b     # default: chat path
    python -m hybrid --limit 2 --model nuextract:latest  # raw path
    python -m hybrid --input cv_benchmark/data/pdfs --source pdf

Input is a folder of ``.txt`` files (the shared OCR cache used by
``llm_parse.benchmark``) or a folder of PDFs (``syntax.bench`` style, text is
extracted with ``cv_pipeline.run``). Output mirrors the other benchmarks:
``pred/<slug>/<cv>.json``, ``raw/<slug>/<cv>.txt``, ``details.json`` and
``report.md``. Scores come from :func:`syntax.evaluate.evaluate`, so the
numbers are directly comparable with ``syntax.bench`` and ``llm_parse``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from syntax.evaluate import aggregate, evaluate

from . import config
from .llm_sections import SectionLLM
from .pipeline import parse_document

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "llm_parse" / "benchmark" / "texts"
DEFAULT_GOLD = ROOT / "cv_benchmark" / "real_cvs_gold_jsons"
PDF_GOLD = ROOT / "cv_benchmark" / "data" / "json"
RESULT_DIR = Path(__file__).resolve().parent / "results"

COLUMNS = (
    ("overall", "global"),
    ("identity.accuracy", "identité"),
    ("summary_f1", "résumé"),
    ("experiences.f1", "exp. F1"),
    ("experiences.start", "début"),
    ("experiences.end", "fin"),
    ("experiences.bullets_f1", "puces"),
    ("education.f1", "formation"),
    ("skills_f1", "compét."),
    ("languages.f1", "langues"),
    ("certifications_f1", "certifs"),
)


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _f(value: float) -> str:
    return f"{value:.3f}"


def _items(path: Path, source: str) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        return []
    texts = sorted(path.glob("*.txt"))
    pdfs = sorted(path.glob("*.pdf"))
    if source == "txt":
        return texts
    if source == "pdf":
        return pdfs
    return texts or pdfs


def _read(item: Path) -> tuple[str, str | None]:
    if item.suffix.lower() == ".pdf":
        from cv_pipeline import run

        result = run(item)
        return result.text, result.error
    return item.read_text(encoding="utf-8"), None


def _gold_for(item: Path, gold_dir: Path) -> Path:
    cv_id = item.stem.split("__")[0] if item.suffix.lower() == ".pdf" else item.stem
    return gold_dir / f"{cv_id}.json"


def _summary_table(rows: list[dict]) -> str:
    head = "| modèle | n | " + " | ".join(label for _, label in COLUMNS) + \
        " | fallback | appels LLM | à revoir |"
    sep = "|" + "---|" * (2 + len(COLUMNS) + 3)
    lines = [head, sep]
    by_model: dict[str, list[dict]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
    for model, group in by_model.items():
        scores = aggregate([row["scores"] for row in group])
        cells = " | ".join(_f(scores.get(key, 0.0)) for key, _ in COLUMNS)
        fallbacks = sum(bool(row["fallback_used"]) for row in group)
        calls = sum(row["llm_calls"] for row in group) / len(group)
        review = sum(len(row["needs_review"]) for row in group) / len(group)
        lines.append(
            f"| {model} | {len(group)} | {cells} | {fallbacks} | "
            f"{calls:.1f} | {review:.1f} |"
        )
    if len(by_model) > 1:
        scores = aggregate([row["scores"] for row in rows])
        cells = " | ".join(_f(scores.get(key, 0.0)) for key, _ in COLUMNS)
        fallbacks = sum(bool(row["fallback_used"]) for row in rows)
        calls = sum(row["llm_calls"] for row in rows) / len(rows)
        review = sum(len(row["needs_review"]) for row in rows) / len(rows)
        lines.append(
            f"| **toutes** | **{len(rows)}** | {cells} | {fallbacks} | "
            f"{calls:.1f} | {review:.1f} |"
        )
    return "\n".join(lines)


def _per_cv_table(rows: list[dict]) -> str:
    head = "| cv | global | fallback | appels LLM | à revoir |"
    sep = "|---|---|---|---|---|"
    lines = [head, sep]
    for row in rows:
        lines.append(
            f"| {row['cv']} | {_f(row['scores']['overall'])} | "
            f"{row['fallback_used']} | {row['llm_calls']} | "
            f"{', '.join(row['needs_review']) or '—'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hybrid CV parser benchmark")
    ap.add_argument("--input", default=str(DEFAULT_INPUT),
                    help="folder of .txt or .pdf files, or one file")
    ap.add_argument("--gold", help="gold JSON folder (default: per source)")
    ap.add_argument("--source", choices=("auto", "txt", "pdf"), default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=config.DEFAULT_MODEL)
    ap.add_argument("--no-llm", action="store_true", help="regex-only smoke test")
    ap.add_argument("--llm-certifications", action="store_true",
                    help="use the LLM for the certifications section too")
    ap.add_argument("--out", help="output folder (default: results/<timestamp>)")
    args = ap.parse_args(argv)

    input_path = Path(args.input)
    items = _items(input_path, args.source)
    if args.limit:
        items = items[:args.limit]
    if not items:
        print(f"aucune entrée dans {input_path}", file=sys.stderr)
        return 1

    is_pdf = items[0].suffix.lower() == ".pdf"
    gold_dir = Path(args.gold) if args.gold else (PDF_GOLD if is_pdf
                                                 else DEFAULT_GOLD)
    if not gold_dir.exists():
        print(f"dossier gold absent : {gold_dir}", file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else RESULT_DIR / datetime.now().strftime(
        "hybrid_%Y%m%d_%H%M%S"
    )
    slug = _slug("hybrid" if args.no_llm else args.model)
    pred_dir = out / "pred" / slug
    raw_dir = out / "raw" / slug
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    llm = None if args.no_llm else SectionLLM(model=args.model)
    rows: list[dict] = []
    inputs: dict[str, dict] = {}

    for index, item in enumerate(items, 1):
        cv_id = item.stem.split("__")[0] if is_pdf else item.stem
        gold_path = _gold_for(item, gold_dir)
        if not gold_path.exists():
            print(f"[skip] {cv_id}: gold absent ({gold_path})", file=sys.stderr)
            continue

        print(f"[{index}/{len(items)}] {cv_id} ...", end=" ", flush=True)
        started = time.perf_counter()
        text: str | None = None
        try:
            text, extraction_error = _read(item)
            result = parse_document(
                text,
                use_llm=not args.no_llm,
                llm=llm,
                model=args.model,
                llm_certifications=args.llm_certifications,
            )
            gold = json.loads(gold_path.read_text(encoding="utf-8"))
            scores = evaluate(gold, result.data)
            error = extraction_error or result.error
        except Exception as exc:  # noqa: BLE001 - a benchmark must not abort
            print(f"ERREUR {type(exc).__name__}: {exc}", flush=True)
            from syntax.schema import empty

            gold = json.loads(gold_path.read_text(encoding="utf-8"))
            scores = evaluate(gold, empty())
            result = None
            error = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - started) * 1000
        if result is not None:
            (pred_dir / f"{cv_id}.json").write_text(
                json.dumps(result.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if result.llm_raw:
                (raw_dir / f"{cv_id}.txt").write_text(
                    result.llm_raw, encoding="utf-8"
                )

        row = {
            "model": slug,
            "cv": cv_id,
            "json_ok": error is None,
            "error": error,
            "fallback_used": bool(result.fallback_used) if result else False,
            "llm_calls": result.llm_calls if result else 0,
            "needs_review": result.needs_review if result else [],
            "sections_found": result.sections_found if result else [],
            "latency_ms": elapsed_ms,
            "scores": scores,
        }
        rows.append(row)
        inputs[cv_id] = {
            "path": str(item),
            "chars": len(text) if text else 0,
            "gold": str(gold_path),
        }
        status = "—" if result is None else (
            ", ".join(result.needs_review) or "ok"
        )
        print(f"global={scores['overall']:.3f} fallback="
              f"{row['fallback_used']} review={status}", flush=True)

    if not rows:
        print("aucun CV exploitable", file=sys.stderr)
        return 1

    (out / "details.json").write_text(
        json.dumps({"inputs": inputs, "rows": rows}, ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )
    table = _summary_table(rows)
    per_cv = _per_cv_table(rows)
    review_rows = [row for row in rows if row["needs_review"] or row["error"]]
    review_md = "\n".join(
        f"- `{row['cv']}`: {', '.join(row['needs_review']) or row['error']}"
        for row in review_rows
    ) or "Aucun champ à revoir."

    md = [
        "# Hybrid — regex sections + LLM sections",
        "",
        f"- entrée : `{input_path}`",
        f"- gold : `{gold_dir}`",
        f"- modèle : `{args.model if not args.no_llm else 'aucun (--no-llm)'}`",
        f"- certifications LLM : {args.llm_certifications}",
        "",
        "## Moyennes",
        "",
        table,
        "",
        "## Par CV",
        "",
        per_cv,
        "",
        "## Champs à revoir",
        "",
        review_md,
        "",
    ]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + table)
    print("\n" + per_cv)
    print(f"\nrésultats : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
