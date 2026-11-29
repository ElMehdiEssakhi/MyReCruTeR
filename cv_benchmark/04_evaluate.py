"""Étape 4 : lance les approches d'une famille sur les PDF concernés.

Usage :
  python 04_evaluate.py --family classic
  python 04_evaluate.py --family ocr --approaches tesseract rapidocr
  python 04_evaluate.py --family layout --use-cache
  python 04_evaluate.py --family digital --use-cache
  python 04_evaluate.py --family scan --use-cache
  python 04_evaluate.py --family classic --limit 10     # test rapide

Cache  : results/extracted/<famille>/<approche>/<pdf>.txt  (+ .err si échec) + times.json
Sortie : results/results_<famille>.csv

Avec --use-cache, un texte déjà extrait pour la même approche dans une AUTRE famille
est réutilisé (copié dans le cache courant) : les familles `digital`/`scan` ne
relancent donc pas PyMuPDF, Tesseract, etc., seulement ce qui manque (Docling sans
OCR pour `digital`, Docling+RapidOCR pour `scan`).

Attention : le cache ne connaît pas la configuration de l'extracteur. Après avoir
modifié un extracteur, supprimer results/extracted/<famille>/<approche>/ ou relancer
sans --use-cache.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from common import JSON_DIR, PDF_DIR, RESULTS
from extractors import FAMILIES
from metrics import all_metrics


def _shared_caches() -> dict[str, list[Path]]:
    """Cache existants indexés par nom d'approche, toutes familles confondues.

    Les familles se recouvrent volontairement (pymupdf dans `classic` et `digital`,
    tesseract dans `ocr` et `scan`...) : un texte déjà extrait ailleurs est réutilisé.
    """
    index: dict[str, list[Path]] = {}
    for d in sorted((RESULTS / "extracted").glob("*/*")):
        if d.is_dir():
            index.setdefault(d.name, []).append(d)
    return index


def _reuse(cache: Path, stem: str, index: dict[str, list[Path]]):
    """(texte, erreur, durée, dossier source) déjà extrait pour cette approche."""
    for src in index.get(cache.name, []):
        if src == cache:
            continue
        txt_file = src / f"{stem}.txt"
        if not txt_file.exists():
            continue
        err_file = src / f"{stem}.err"
        error = err_file.read_text(encoding="utf-8") if err_file.exists() else ""
        times_file = src / "times.json"
        times = json.loads(times_file.read_text(encoding="utf-8")) if times_file.exists() else {}
        return txt_file.read_text(encoding="utf-8"), error, times.get(stem, float("nan")), src
    return None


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
    shared = _shared_caches() if args.use_cache else {}
    reused = 0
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
            source = ""
            if args.use_cache and txt_file.exists():
                text = txt_file.read_text(encoding="utf-8")
                error = err_file.read_text(encoding="utf-8") if err_file.exists() else ""
                elapsed = times.get(pdf.stem, float("nan"))
            elif args.use_cache and (found := _reuse(cache, pdf.stem, shared)):
                text, error, elapsed, src = found
                txt_file.write_text(text, encoding="utf-8")
                if error:
                    err_file.write_text(error, encoding="utf-8")
                elif err_file.exists():
                    err_file.unlink()
                if not pd.isna(elapsed):
                    times[pdf.stem] = elapsed
                    times_file.write_text(json.dumps(times), encoding="utf-8")
                source = f"  (cache {src.parent.name})"
                reused += 1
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
            print(f"[{approach}] {i}/{len(pdfs)} {pdf.name}{source}"
                  + (f"  ERREUR: {error}" if error else ""))

        times_file.write_text(json.dumps(times), encoding="utf-8")   # une fois par approche

    if reused:
        print(f"{reused} extraction(s) reprise(s) du cache d'une autre famille")

    if not rows:
        raise SystemExit("Aucune mesure produite : vérifier les PDF présents dans data/pdfs.")

    out = RESULTS / f"results_{args.family}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Résultats : {out}")


if __name__ == "__main__":
    main()