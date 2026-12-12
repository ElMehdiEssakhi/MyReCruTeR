"""CLI du routeur.

Exemples
--------
Auditer les décisions sans rien extraire (rapide) :

    python -m cv_pipeline.cli cv_benchmark/data/pdfs --classify

Extraire un dossier dans ``out/`` (un ``.txt`` + un ``.json`` par PDF) :

    python -m cv_pipeline.cli mes_cv --out out

Forcer une route (utile pour comparer, ou si un PDF est mal classé) :

    python -m cv_pipeline.cli cv.pdf --force ocr
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .detect import analyze, is_image
from .pipeline import ROUTES, Result, run


def _paths(targets: list[str]) -> list[Path]:
    found: list[Path] = []
    for target in targets:
        path = Path(target)
        if path.is_dir():
            documents = [p for p in path.iterdir()
                         if p.is_file()
                         and (p.suffix.lower() == ".pdf" or is_image(p))]
            found.extend(sorted(documents, key=lambda p: p.name.lower()))
        elif path.suffix.lower() == ".pdf" or is_image(path):
            found.append(path)
        else:
            print(f"ignoré (ni PDF ni image) : {target}", file=sys.stderr)
    return found


def _print_classification(analyses) -> None:
    header = f"{'document':<45} {'route':<12} {'type':<16} {'chars':>6}  raison"
    print(header)
    print("-" * len(header))
    for a in analyses:
        print(f"{a.path.stem[:45]:<45} {a.route:<12} {a.kind:<16} "
              f"{a.chars_per_page:>6.0f}  {a.reason}")
    counts = Counter(a.route for a in analyses)
    print()
    print("Répartition : " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Routage dynamique d'extraction de CV")
    ap.add_argument("targets", nargs="+", help="fichiers PDF ou images, ou dossiers")
    ap.add_argument("--classify", action="store_true",
                    help="affiche seulement la décision de routage (aucune extraction)")
    ap.add_argument("--out", help="dossier de sortie (.txt + .json par document)")
    ap.add_argument("--csv", help="écrit un CSV récapitulatif")
    ap.add_argument("--force", choices=ROUTES,
                    help="force une route pour tous les documents")
    ap.add_argument("--limit", type=int, default=0, help="ne traiter que N documents")
    ap.add_argument("--json", action="store_true", help="écrit les résultats en JSON sur stdout")
    args = ap.parse_args(argv)

    paths = _paths(args.targets)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("aucun document trouvé", file=sys.stderr)
        return 1

    if args.classify:
        _print_classification([analyze(p) for p in paths])
        return 0

    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    results: list[Result] = []
    for i, path in enumerate(paths, 1):
        result = run(path, force=args.force)  # type: ignore[arg-type]
        results.append(result)
        status = "ok" if not result.error else f"ERREUR {result.error}"
        print(f"[{i}/{len(paths)}] {path.stem} -> {result.route} "
              f"({result.chars} car., {result.seconds}s) {status}", flush=True)
        if out:
            (out / f"{path.stem}.txt").write_text(result.text, encoding="utf-8")
            (out / f"{path.stem}.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8")

    if args.csv:
        import pandas as pd
        rows = []
        for result in results:
            row = result.to_dict()
            row["evidence"] = json.dumps(row["evidence"], ensure_ascii=False)
            row["fallbacks"] = ";".join(row["fallbacks"])
            row["notes"] = " | ".join(row["notes"])
            row["path"] = str(row["path"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(args.csv, index=False, encoding="utf-8")
        print(f"CSV : {args.csv}")

    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))

    failed = [r for r in results if r.error]
    print()
    print("Répartition : " + ", ".join(
        f"{k}={v}" for k, v in Counter(r.route for r in results).most_common()))
    if failed:
        print(f"{len(failed)} extraction(s) en erreur")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
