"""Étape 6 : table de décision par condition d'entrée.

Répond à « quel outil pour quelle entrée ? » plutôt que « quel moteur gagne en
moyenne ? ». Une cellule = (type d'entrée × mise en page), et le gagnant de chaque
cellule est le candidat à retenir pour ce cas précis.

Usage :
  python 06_decision_table.py                    # familles digital + scan
  python 06_decision_table.py --arm scan
  python 06_decision_table.py --metric field_recall_fuzzy
  python 06_decision_table.py --min-coverage 0.8

Entrée : results/results_digital.csv, results/results_scan.csv
Sortie : results/decision_table.md, results/decision_table.csv
         (avec --arm : decision_table_<arm>.md/.csv, pour ne pas écraser la table
         complète quand on explore une seule condition)
"""
from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd

from common import RESULTS

ARMS = ("digital", "scan")
# Ordre d'affichage : entrées puis mises en page.
INPUTS = ("digital", "scan_light", "scan_heavy")
LAYOUTS = ("one_column", "sidebar", "table")
# Une famille est nommée par la condition d'entrée, sauf `digital` dont les PDF
# natifs portent le `kind` "native".
INPUT_OF_KIND = {"native": "digital"}
# Métriques où plus bas = mieux (sinon plus haut = mieux).
LOWER_IS_BETTER = {"cer"}
# Départage quand la métrique principale est à égalité.
TIEBREAK = ("token_f1", "temps_s")


def _fmt(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"


def _load(arms: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    frames, missing = [], []
    for arm in arms:
        path = RESULTS / f"results_{arm}.csv"
        if not path.exists():
            missing.append(path.name)
            continue
        frame = pd.read_csv(path)
        frame["arm"] = arm
        frames.append(frame)

    if not frames:
        raise SystemExit(
            "Aucun résultat par condition d'entrée. Lancer d'abord :\n"
            "  python 04_evaluate.py --family digital --use-cache\n"
            "  python 04_evaluate.py --family scan --use-cache\n"
            f"Fichiers attendus : {', '.join(missing)}"
        )

    df = pd.concat(frames, ignore_index=True)
    df["input"] = df["kind"].map(INPUT_OF_KIND).fillna(df["kind"])
    # Un même PDF ne doit compter qu'une fois, même si le CSV a été concaténé deux fois.
    return df.drop_duplicates(subset=["approach", "cv_id", "template", "kind"],
                              keep="last"), missing


def _rank(cell: pd.DataFrame, metric: str, min_coverage: float) -> tuple[pd.DataFrame, int]:
    """Classe les approches d'une cellule. Renvoie (classement, nb de PDF de la cellule)."""
    total = cell[["cv_id", "template", "kind"]].drop_duplicates().shape[0]
    spec = {
        "n": ("cv_id", "size"),
        "token_f1": ("token_f1", "mean"),
        "field_recall": ("field_recall", "mean"),
        "field_recall_fuzzy": ("field_recall_fuzzy", "mean"),
        "cer": ("cer", "mean"),
        "temps_s": ("time_s", "mean"),
        "erreurs": ("error", lambda s: int(s.dropna().astype(str).str.strip().ne("").sum())),
        "vides": ("n_chars", lambda s: int(s.fillna(0).eq(0).sum())),
    }
    spec[metric] = (metric, "mean")          # la métrique de classement peut être l'une des précédentes
    agg = cell.groupby("approach").agg(**spec)
    agg["_eligible"] = agg["n"] >= total * min_coverage
    # Vrai = ordre croissant. La métrique principale monte sauf si plus bas = mieux.
    ascending = [False, metric in LOWER_IS_BETTER, False, True]
    agg = agg.sort_values(["_eligible", metric, *TIEBREAK],
                          ascending=ascending, na_position="last")
    return agg, total


def _detail_table(ranking: pd.DataFrame, total: int, metric: str) -> str:
    winner = ranking.index[0]
    columns = {
        "rang": range(1, len(ranking) + 1),
        "approche": [f"**{a}**" if a == winner else a for a in ranking.index],
        metric: ranking[metric],
    }
    for extra in ("token_f1", "field_recall", "field_recall_fuzzy", "cer"):
        if extra != metric:
            columns[extra] = ranking[extra]
    columns["temps_s"] = ranking["temps_s"]
    columns["couverture"] = [f"{n}/{total}" for n in ranking["n"]]
    columns["erreurs"] = ranking["erreurs"]
    columns["vides"] = ranking["vides"]

    table = pd.DataFrame(columns)
    for column in table.columns:                 # ne formate que les mesures
        if pd.api.types.is_float_dtype(table[column]):
            table[column] = [_fmt(v) for v in table[column]]
        elif pd.api.types.is_integer_dtype(table[column]):
            table[column] = [str(int(v)) for v in table[column]]
    note = " (plus bas = mieux)" if metric in LOWER_IS_BETTER else ""
    return f"Classement par `{metric}`{note} ; départage `token_f1` puis temps.\n\n" \
           + table.to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, help="une seule famille de condition (défaut : les deux)")
    ap.add_argument("--metric", default="field_recall",
                    choices=["field_recall", "field_recall_fuzzy", "token_f1", "cer"],
                    help="métrique de classement (défaut : field_recall)")
    ap.add_argument("--min-coverage", type=float, default=1.0,
                    help="part des PDF d'une cellule qu'une approche doit couvrir pour "
                         "être classable (défaut : 1.0)")
    args = ap.parse_args()

    arms = (args.arm,) if args.arm else ARMS
    df, missing = _load(arms)

    inputs = [i for i in INPUTS if i in set(df["input"])]
    inputs += sorted(set(df["input"]) - set(inputs))
    layouts = [t for t in LAYOUTS if t in set(df["template"])]
    layouts += sorted(set(df["template"]) - set(layouts))

    out = ["# Table de décision : quel outil pour quelle entrée ?\n"]
    out.append(
        f"Classement par `{args.metric}`"
        + (" (plus bas = mieux)" if args.metric in LOWER_IS_BETTER else "")
        + ", départage `token_f1` puis temps d'extraction. "
        + f"Une approche doit couvrir {args.min_coverage:.0%} des PDF d'une cellule pour "
          "être classable (voir « Données manquantes »).\n"
    )
    out.append("Les cellules sont des moyennes par (type d'entrée × mise en page). "
               "`field_recall` et `token_f1` sont insensibles à l'ordre de lecture ; "
               "`cer` ne l'est pas et pénalise structurellement `sidebar`/`table`.\n")

    # --- Vue d'ensemble : gagnant de chaque cellule -------------------------
    overview = []
    winners_by_input: dict[str, list[str]] = {}
    details, csv_rows, coverage_notes = [], [], []
    for input_type in inputs:
        overview_row = {"entrée": input_type}
        winners_by_input[input_type] = []
        for layout in layouts:
            cell = df[(df["input"] == input_type) & (df["template"] == layout)]
            if cell.empty:
                overview_row[layout] = "—"
                continue
            ranking, total = _rank(cell, args.metric, args.min_coverage)
            winner = ranking.index[0]
            winners_by_input[input_type].append(winner)
            score, seconds = ranking.loc[winner, args.metric], ranking.loc[winner, "temps_s"]
            # Score saturé (plusieurs approches à égalité) : le gagnant n'est départagé
            # que par le temps, il faut le dire plutôt que de laisser croire à un gain.
            ties = 0
            if not pd.isna(score):
                classable = ranking[ranking["_eligible"]]
                ties = int((classable[args.metric].round(9) == round(score, 9)).sum())
            tied = f" · {ties} à égalité" if ties > 1 else ""
            overview_row[layout] = f"**{winner}**<br>{_fmt(score)} · {_fmt(seconds, 1)} s{tied}"

            for position, (approach, values) in enumerate(ranking.iterrows(), 1):
                csv_row = dict(
                    input=input_type, layout=layout, approach=approach, rank=position,
                    winner=approach == winner, n=int(values["n"]), total=total,
                    token_f1=values["token_f1"], field_recall=values["field_recall"],
                    cer=values["cer"], time_s=values["temps_s"],
                    errors=int(values["erreurs"]), empty=int(values["vides"]),
                )
                csv_row[args.metric] = values[args.metric]
                csv_rows.append(csv_row)
                if values["n"] < total:
                    coverage_notes.append(
                        f"- `{approach}` sur {input_type} × {layout} : "
                        f"{int(values['n'])}/{total} PDF mesurés"
                    )
            details.append(
                f"### {input_type} × {layout} — {total} PDF\n\n"
                f"Gagnant : **{winner}** (`{args.metric}` = {_fmt(score)}, "
                f"{_fmt(seconds, 1)} s/PDF)\n\n"
                + _detail_table(ranking, total, args.metric) + "\n"
            )
        overview.append(overview_row)

    out.append("## Vue d'ensemble\n")
    out.append(pd.DataFrame(overview).to_markdown(index=False) + "\n")

    # --- Synthèse par type d'entrée ----------------------------------------
    out.append("## Synthèse\n")
    for input_type in inputs:
        winners = winners_by_input.get(input_type, [])
        if not winners:
            continue
        counts = Counter(winners)
        share = ", ".join(f"`{name}` {n}/{len(winners)}" for name, n in counts.most_common())
        out.append(f"- **{input_type}** : {share}")
    out.append("")

    # --- Détail -------------------------------------------------------------
    out.append("## Détail par cellule\n")
    out.extend(details)

    # --- Données manquantes -------------------------------------------------
    out.append("## Données manquantes\n")
    notes = []
    for name in missing:
        family = name.removeprefix("results_").removesuffix(".csv")
        notes.append(f"- `{name}` absent : `python 04_evaluate.py --family {family} --use-cache`")
    if coverage_notes:
        notes += coverage_notes
    if not notes:
        notes.append("Aucune : toutes les approches couvrent tous les PDF de leur cellule.")
    out.append("\n".join(notes) + "\n")

    text = "\n".join(out)
    suffix = f"_{args.arm}" if args.arm else ""
    md_path = RESULTS / f"decision_table{suffix}.md"
    csv_path = RESULTS / f"decision_table{suffix}.csv"
    md_path.write_text(text, encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(text)
    print(f"Écrit : {md_path} et {csv_path}")


if __name__ == "__main__":
    main()
