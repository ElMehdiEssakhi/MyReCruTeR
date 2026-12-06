"""Banc d'évaluation du parseur sur le corpus ``cv_benchmark``.

    python -m syntax.bench                    # 90 PDF numériques
    python -m syntax.bench --route all        # 126 PDF, scans compris (~3 min)
    python -m syntax.bench --limit 12 --json out.json

Le score est calculé par :func:`syntax.evaluate.evaluate`, puis moyenné par
mise en page et par route d'extraction. C'est volontairement plus fin que le
``field_recall`` de ``cv_benchmark`` : ici on vérifie que la date est rattachée
à la bonne expérience, pas seulement qu'elle existe dans le texte.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import parse
from .evaluate import aggregate, evaluate

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "cv_benchmark"
PDF_DIR = BENCH / "data" / "pdfs"
JSON_DIR = BENCH / "data" / "json"
RESULTS = Path(__file__).resolve().parent / "results"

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


def _parts(pdf: Path) -> tuple[str, str, str]:
    parts = pdf.stem.split("__")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return parts[0], "unknown", parts[-1]


def _keep(pdf: Path, route: str, layouts: set[str] | None) -> bool:
    _, layout, variant = _parts(pdf)
    if layouts and layout not in layouts:
        return False
    if route == "digital":
        return variant == "native"
    if route == "ocr":
        return variant.startswith("scan")
    return True


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _table(groups: dict[tuple[str, str], list[dict]]) -> str:
    head = "| mise en page | route | n | " + " | ".join(
        label for _, label in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 3)
    lines = [head, sep]
    for (layout, route), rows in sorted(groups.items()):
        scores = aggregate(rows)
        cells = " | ".join(_fmt(scores.get(key, 0.0)) for key, _ in COLUMNS)
        lines.append(f"| {layout} | {route} | {len(rows)} | {cells} |")
    all_rows = [row for rows in groups.values() for row in rows]
    if all_rows:
        scores = aggregate(all_rows)
        cells = " | ".join(_fmt(scores.get(key, 0.0)) for key, _ in COLUMNS)
        lines.append(f"| **toutes** | | **{len(all_rows)}** | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Évalue syntax.parse sur cv_benchmark")
    ap.add_argument("--route", choices=("digital", "ocr", "all"), default="digital")
    ap.add_argument("--layouts", nargs="*", help="one_column sidebar table")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", help="écrit les scores par document")
    ap.add_argument("--md", help="écrit le tableau markdown")
    args = ap.parse_args(argv)

    from cv_pipeline import run

    layouts = set(args.layouts) if args.layouts else None
    pdfs = [p for p in sorted(PDF_DIR.glob("*.pdf"))
            if _keep(p, args.route, layouts)]
    if args.limit:
        pdfs = pdfs[:args.limit]
    if not pdfs:
        print("aucun PDF à évaluer", file=sys.stderr)
        return 1

    groups: dict[tuple[str, str], list[dict]] = {}
    details: list[dict] = []
    for n, pdf in enumerate(pdfs, 1):
        cv_id, layout, variant = _parts(pdf)
        gold_path = JSON_DIR / f"{cv_id}.json"
        if not gold_path.exists():
            continue
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        result = run(pdf)
        scores = evaluate(gold, parse(result.text))
        groups.setdefault((layout, result.route), []).append(scores)
        details.append(dict(pdf=pdf.stem, layout=layout, variant=variant,
                            route=result.route, chars=result.chars,
                            error=result.error, **scores))
        if n % 10 == 0 or n == len(pdfs):
            print(f"[{n}/{len(pdfs)}] {pdf.stem} -> {result.route} "
                  f"global={scores['overall']:.3f}", flush=True)

    table = _table(groups)
    print()
    print(table)

    if args.md:
        out = Path(args.md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8")
        print(f"\ntableau : {out}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(details, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"détails : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
