"""Étape 5 : rapport d'une famille (ou de toutes).

Usage :
  python 05_report.py classic
  python 05_report.py ocr
  python 05_report.py layout
  python 05_report.py all        # compare tout (utile pour le benchmark C)

Entrée : results/results_<famille>.csv
Sortie : results/report_<famille>.md
"""
import sys

import pandas as pd

from common import RESULTS

family = sys.argv[1] if len(sys.argv) > 1 else "classic"

if family == "all":
    files = sorted(RESULTS.glob("results_*.csv"))
    if not files:
        raise SystemExit("Aucun results_*.csv trouvé : lancez d'abord 04_evaluate.py.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
else:
    path = RESULTS / f"results_{family}.csv"
    if not path.exists():
        raise SystemExit(f"{path.name} introuvable : lancez 04_evaluate.py --family {family}.")
    df = pd.read_csv(path)

df["layout"] = df["template"] + " / " + df["kind"]
metrics = ["field_recall", "field_recall_fuzzy", "token_f1", "cer", "exp_order", "time_s"]
out = [f"# Rapport : {family}\n", f"{df['cv_id'].nunique()} CV, {len(df)} mesures.\n"]

# 1. Classement global : une ligne par approche
rank = (df.groupby("approach")[metrics].mean().round(3)
          .sort_values("field_recall", ascending=False))
out.append(f"## Classement global (trié par field_recall)\n\n{rank.to_markdown()}\n")

# 2. Détail par type de PDF (natif / scan_light / scan_heavy)
by_kind = df.pivot_table(index="approach", columns="kind",
                         values=["field_recall", "cer"], aggfunc="mean").round(3)
out.append(f"## Par type de PDF\n\n{by_kind.to_markdown()}\n")

# 3. Tableaux croisés approche x (template / type) pour chaque métrique
for m in metrics:
    pv = df.pivot_table(index="approach", columns="layout", values=m, aggfunc="mean").round(3)
    out.append(f"## {m} : approche x mise en page\n\n{pv.to_markdown()}\n")

# 4. Fiabilité : erreurs d'extraction et extractions vides
err = df[df["error"].notna() & (df["error"].astype(str) != "")].groupby("approach").size().rename("erreurs")
empty = df[df["n_chars"] == 0].groupby("approach").size().rename("textes vides")
rel = pd.concat([err, empty], axis=1).fillna(0).astype(int)
if len(rel):
    out.append(f"## Fiabilité\n\n{rel.to_markdown()}\n")

text = "\n".join(out)
(RESULTS / f"report_{family}.md").write_text(text, encoding="utf-8")
print(text)