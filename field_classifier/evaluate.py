"""Modèle et référence évalués sur les mêmes plis stratifiés."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold

from .baseline import predict_baseline
from .classes import CLASSES, OTHER
from .data import load_dataset, merge_rare, write_csv
from .model import SEED, build_model
from .storage import REPO_ROOT, is_synthetic

FOLDS = 5
MIN_GAIN = 0.05  # seuil de décision, choisi avant mesure


def _cross_validate(texts, y, seed):
    pred = np.empty(len(y), dtype=object)
    score = np.zeros(len(y))
    why = [""] * len(y)
    folds = []
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in splitter.split(texts, y):
        model = build_model().fit([texts[i] for i in train], y[train])
        proba = model.predict_proba([texts[i] for i in test])
        pred[test] = model.classes_[proba.argmax(1)]
        score[test] = proba.max(1)
        folds.append(test)
        names = model["tfidf"].get_feature_names_out()
        coef = model["clf"].coef_
        x = model["tfidf"].transform([texts[i] for i in test])
        for row, i in enumerate(test):
            if pred[i] != y[i]:
                k = list(model.classes_).index(pred[i])
                # binaire : une seule ligne de coefficients (classe 1)
                weights = coef[k] if len(coef) > 1 else coef[0] * (1 if k else -1)
                contrib = x[row].multiply(weights).toarray().ravel()
                why[i] = ", ".join(repr(str(names[j]).split("__", 1)[1])
                                   for j in contrib.argsort()[::-1][:5]
                                   if contrib[j] > 0)
    return pred, score, folds, why


def _macro(y, p, labels) -> float:
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def _bootstrap(y, model, base, labels, n=2000):
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(_macro(y[i], model[i], labels) - _macro(y[i], base[i], labels))
    return np.percentile(diffs, [2.5, 97.5])


def _table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def recommend(gain: float, low: float, high: float) -> str:
    if gain >= MIN_GAIN and low > 0:
        return "KEEP (garder le modèle)"
    if high < MIN_GAIN:
        return "DROP (les règles suffisent)"
    return "LABEL MORE (étiqueter davantage)"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def evaluate(data: Path) -> dict:
    raw = load_dataset(data)
    rows, merged, set_aside = merge_rare(raw, FOLDS)
    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=object)
    labels = [c for c in CLASSES if c in set(y)]
    base = np.array([predict_baseline(t)[0] for t in texts], dtype=object)
    base[np.isin(base, list(merged))] = OTHER
    model, score, folds, why = _cross_validate(texts, y, SEED)

    f_model, f_base = _macro(y, model, labels), _macro(y, base, labels)
    low, high = _bootstrap(y, model, base, labels)
    seeds = [_macro(y, _cross_validate(texts, y, s)[0], labels)
             for s in range(10)]
    synthetic = is_synthetic(data)

    out = data / "reports"
    out.mkdir(exist_ok=True)
    md = ["# Classifieur de domaine CV : rapport d'évaluation", ""]
    if synthetic:
        md += ["> **TEST DE RÉGRESSION SUR CV SYNTHÉTIQUES.** Ces chiffres ne "
               "mesurent PAS la précision sur de vrais CV.", ""]
    md += ["## 1. Résultats mesurés", "",
           f"CV étiquetés : {len(raw)} ; évalués : {len(rows)} ; "
           f"mis de côté : {len(set_aside)}.",
           f"Classes fusionnées dans `other` (< {FOLDS} exemples) : "
           f"{merged or 'aucune'}.", "",
           _table(["Méthode", "Macro-F1", "Exactitude",
                   "F1 par pli (moy. ± écart-type)"],
                  [[name, f"{_macro(y, p, labels):.3f}",
                    f"{accuracy_score(y, p):.3f}",
                    "{:.3f} ± {:.3f}".format(
                        np.mean([_macro(y[t], p[t], labels) for t in folds]),
                        np.std([_macro(y[t], p[t], labels) for t in folds]))]
                   for name, p in (("TF-IDF + LogReg", model),
                                   ("Mots-clés", base))]), "",
           f"Gain du modèle : {f_model - f_base:+.3f} "
           f"(IC 95 % bootstrap apparié : {low:+.3f} à {high:+.3f}).",
           f"Modèle sur 10 autres découpages : macro-F1 de {min(seeds):.3f} "
           f"à {max(seeds):.3f}.", "", "## 2. Résultats par classe"]
    matrix_labels = labels + sorted((set(model) | set(base)) - set(labels))
    for name, p in (("Modèle", model), ("Mots-clés", base)):
        rep = classification_report(y, p, labels=labels, output_dict=True,
                                    zero_division=0)
        md += ["", f"### {name}", "", _table(
            ["classe", "n", "précision", "rappel", "F1"],
            [[c, int(rep[c]["support"])] + [f"{rep[c][k]:.2f}" for k in
             ("precision", "recall", "f1-score")] for c in labels]), "",
            "Matrice de confusion (lignes = vrai, colonnes = prédit)", "",
            _table(["vrai \\ prédit"] + matrix_labels,
                   [[c] + list(line) for c, line in zip(
                       matrix_labels,
                       confusion_matrix(y, p, labels=matrix_labels))])]
    lang = np.array([r["lang"] or "unknown" for r in rows])
    lang_rows = []
    for code in sorted(set(lang)):
        i = lang == code
        present = sorted(set(y[i]))
        lang_rows.append([code, int(i.sum()), len(present)] + [
            f"{v:.3f}" for p in (model, base)
            for v in (accuracy_score(y[i], p[i]), _macro(y[i], p[i], present))])
    md += ["", "## 3. Résultats par langue", "",
           "Le macro-F1 porte sur les classes présentes dans chaque langue : "
           "ne pas comparer les langues entre elles.", "",
           _table(["langue", "n", "classes", "exact. modèle", "F1 modèle",
                   "exact. mots-clés", "F1 mots-clés"], lang_rows),
           "", "## 4. Erreurs typiques du modèle", ""]
    wrong = [i for i in range(len(y)) if model[i] != y[i]]
    pairs = Counter((y[i], model[i]) for i in wrong)
    md += [_table(["vrai", "prédit", "nombre"],
                  [[a, b, n] for (a, b), n in pairs.most_common()]), ""]
    errors = [{"id": rows[i]["id"], "vrai": y[i], "modele": model[i],
               "score": f"{score[i]:.2f}", "mots_cles": base[i],
               "lang": lang[i], "caracteres": len(texts[i]),
               "indices": why[i]} for i in wrong]
    md += [f"- `{e['id']}` ({e['lang']}, {e['caracteres']} car.) : {e['vrai']} → "
           f"{e['modele']} (score {e['score']}) ; indices : {e['indices']}"
           for e in sorted(errors, key=lambda e: -float(e["score"]))[:20]]

    verdict = ("AUCUNE (données synthétiques)" if synthetic
               else recommend(f_model - f_base, low, high))
    md += ["", "## 5. Recommandation", "", f"**{verdict}**", "",
           f"Règle fixée avant mesure : KEEP si gain ≥ {MIN_GAIN} et borne basse "
           "> 0 ; DROP si borne haute < "
           f"{MIN_GAIN} ; sinon LABEL MORE.", "",
           "## 6. Hypothèses et limites (non mesurées)", "",
           "- Avec environ 100 CV, résultats indicatifs, surtout par classe et "
           "par langue.",
           "- Les étiquettes sont supposées correctes (accord entre annotateurs "
           "non mesuré).",
           "- L'échantillon est supposé représentatif des futurs candidats.",
           "- L'IC bootstrap ne couvre pas toute la variabilité "
           "d'entraînement.",
           "- Le score est une probabilité non calibrée.",
           "- L'anonymisation est heuristique, complétée par relecture humaine.",
           "- Les biais (genre, âge, origine) n'ont pas été évalués.",
           "", "## 7. Reproductibilité", ""]
    digest = hashlib.sha256("".join(
        f"{r['id']}|{r['label']}|{r['text']}" for r in raw).encode()).hexdigest()
    rules = hashlib.sha256(Path(__file__).with_name("baseline.py")
                           .read_bytes()).hexdigest()
    md += [f"- graine {SEED}, {FOLDS} plis, Python {platform.python_version()}, "
           f"scikit-learn {sklearn.__version__}, numpy {np.__version__}",
           f"- commit `{_git_commit()}`", f"- données sha256 `{digest[:16]}`",
           f"- baseline.py sha256 `{rules[:16]}`"]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if errors:
        write_csv(out / "errors.csv", errors, list(errors[0]))
    else:
        (out / "errors.csv").unlink(missing_ok=True)
    print(f"Rapport : {out / 'report.md'}")
    return {"model": f_model, "baseline": f_base, "verdict": verdict}
