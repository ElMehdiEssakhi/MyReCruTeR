# field_classifier : domaine d'un CV (preuve de concept)

Étape ajoutée après `cv_pipeline` (extraction inchangée). Le backend n'est pas
modifié. Sortie : `{"field": ..., "score": ...}`. Aucun rejet automatique.

## Utilisation (depuis la racine du dépôt, PowerShell)

```powershell
pip install -r field_classifier/requirements.txt   # ou : uv pip install -r ...
$env:CV_CLASSIFIER_DATA = "D:\restreint\cv_clf"    # HORS du dépôt
# 1. COMPLIANCE.md puis authorization.json
python -m field_classifier.cli prepare D:\restreint\cv_bruts
# 2. étiqueter labels.csv (voir LABELING.md) ; corriger texts/<id>.txt
python -m field_classifier.cli evaluate            # reports/report.md, errors.csv
python -m field_classifier.cli train               # model/model.joblib
python -m field_classifier.cli predict cv.pdf      # --method baseline possible
```

Relancer `prepare` efface les corrections manuelles d'un texte si l'extraction
anonymisée diffère (et remet `pii_reviewed` à vide) : corrigez après le dernier
`prepare`.

## Tests (données fictives, aucune mesure de précision)

    python -m unittest discover -s field_classifier/tests -v

## Limites connues

- RapidOCR peut télécharger ses modèles au premier usage (les CV ne sont pas
  envoyés). Vérifiez-le si la machine est isolée.
- Score non calibré ; anonymisation heuristique.
- Le routage d'extraction est par document : un PDF mixte perd ses pages
  scannées (limite existante de `cv_pipeline`).
