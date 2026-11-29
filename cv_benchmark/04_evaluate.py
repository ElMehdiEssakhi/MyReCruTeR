"""Étape 4 : lance les approches d'une famille sur les PDF concernés.

Usage :
  python 04_evaluate.py --family classic
  python 04_evaluate.py --family ocr --approaches tesseract rapidocr
  python 04_evaluate.py --family layout --use-cache
  python 04_evaluate.py --family classic --limit 10     # test rapide

Cache  : results/extracted/<famille>/<approche>/<pdf>.txt  (+ .err si échec) + times.json
Sortie : results/results_<famille>.csv

Attention : le cache ne connaît pas la configuration de l'extracteur. Après avoir
modifié un extracteur, supprimer results/extracted/<famille>/<approche>/ ou relancer
sans --use-cache.
"""
import argparse
import json
import time

import pandas as pd

from common import JSON_DIR, PDF_DIR, RESULTS
from extractors import FAMILIES
from metrics import all_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--approaches", nargs="*", help="sous-ensemble de la famille (défaut : toutes)")
    ap.add_argument("--use-cache", action="store_true", help="réutilise les textes déjà extraits")
    ap.add_argument("--limit", type=int, default=0, help="n'évaluer que N PDF (test rapide)")
    args = ap.parse_args()

    fam = FAMILIES[args.family]
    approaches = args.approaches or list(fam["extractors"])
    unknown = [a for a in approaches if a not in fam["extractors"]]
    if unknown:
        raise SystemExit(f"Approches inconnues pour '{args.family}' : {unknown}. "
                         f"Disponibles : {list(fam['extractors'])}")

    pdfs = []
    for p in sorted(PDF_DIR.glob("*.pdf")):
        parts = p.stem.split("__")
        if len(parts) != 3:
            print(f"ignoré (nom inattendu) : {p.name}")
            continue
        if fam["kinds"] is None or parts[2] in fam["kinds"]:
            pdfs.append(p)
    if args.limit:
        pdfs = pdfs[: args.limit]
    print(f"Famille '{args.family}' : {len(pdfs)} PDF x {len(approaches)} approches")

    rows = []
    for approach in approaches:
        extract = fam["extractors"][approach]
        cache = RESULTS / "extracted" / args.family / approach
        cache.mkdir(parents=True, exist_ok=True)
        times_file = cache / "times.json"
        times = json.loads(times_file.read_text(encoding="utf-8")) if times_file.exists() else {}

        for i, pdf in enumerate(pdfs, 1):
            cv_id, template, kind = pdf.stem.split("__")
            cv = json.loads((JSON_DIR / f"{cv_id}.json").read_text(encoding="utf-8"))
            txt_file = cache / f"{pdf.stem}.txt"
            err_file = cache / f"{pdf.stem}.err"
            if args.use_cache and txt_file.exists():
                text = txt_file.read_text(encoding="utf-8")
                error = err_file.read_text(encoding="utf-8") if err_file.exists() else ""
                elapsed = times.get(pdf.stem, float("nan"))
            else:
                t0 = time.perf_counter()
                try:
                    text, error = extract(str(pdf)), ""
                except Exception as e:  # une erreur ne doit pas arrêter tout le benchmark
                    text, error = "", repr(e)[:200]
                elapsed = time.perf_counter() - t0
                txt_file.write_text(text, encoding="utf-8")
                if error:
                    err_file.write_text(error, encoding="utf-8")
                elif err_file.exists():
                    err_file.unlink()
                times[pdf.stem] = elapsed
                times_file.write_text(json.dumps(times), encoding="utf-8")
            rows.append(dict(cv_id=cv_id, template=template, kind=kind, family=args.family,
                             approach=approach, lang=cv["lang"], incomplete=cv["incomplete"],
                             time_s=elapsed, error=error, **all_metrics(cv, text)))
            print(f"[{approach}] {i}/{len(pdfs)} {pdf.name}" + (f"  ERREUR: {error}" if error else ""))

        times_file.write_text(json.dumps(times), encoding="utf-8")   # une fois par approche

    if not rows:
        raise SystemExit("Aucune mesure produite : vérifier les PDF présents dans data/pdfs.")

    out = RESULTS / f"results_{args.family}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Résultats : {out}")


if __name__ == "__main__":
    main()