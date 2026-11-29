# `cv_pipeline` — routage dynamique de l'extraction

Chaque PDF est envoyé vers la route **la moins coûteuse qui peut le lire
correctement**. Aucune décision n'est codée en dur par fichier : tout est calculé
à partir du PDF lui-même, page par page.

| Situation détectée | Route | Ce qui est utilisé | Coût |
|---|---|---|---|
| Couche texte propre + mise en page linéaire | `classic` | pdfplumber | ~0,1–1 s |
| Couche texte propre + mise en page complexe (colonnes, tableaux) | `docling` | Docling, **OCR désactivé** | ~quelques s |
| Pas de couche texte exploitable (scan, couche invisible, glyphes) | `docling_ocr` | Docling + RapidOCR PP-OCRv6 **fr** | ~5–15 s |

L'idée directrice : l'OCR est le seul moyen de lire une image, mais il ne fait que
dégrader un PDF numérique. Docling apporte l'ordre de lecture et les tableaux, mais
uniquement quand la couche texte est fiable.

## Utilisation

```bash
# 1. Auditer les décisions, sans rien extraire (rapide : ~1 s pour 126 PDF)
python -m cv_pipeline.cli cv_benchmark/data/pdfs --classify

# 2. Extraire un dossier ou des fichiers
python -m cv_pipeline.cli mes_cv --out out
python -m cv_pipeline.cli cv_001.pdf cv_002.pdf --out out --csv out/routes.csv

# 3. Forcer une route (comparaison, ou PDF mal classé)
python -m cv_pipeline.cli cv.pdf --force docling_ocr
```

Sortie : un `.txt` (texte extrait) et un `.json` (route, raison, mesures, durée) par
PDF, plus éventuellement un CSV récapitulatif.

En Python :

```python
from cv_pipeline import run

result = run("cv.pdf")
print(result.route, result.chars, result.reason)
print(result.text)
```

`run` ne lève pas : les erreurs sont dans `result.error`, et une escalade éventuelle
est tracée dans `result.fallbacks` / `result.notes`.

## Comment la décision est prise

Tout est mesuré avec PyMuPDF (aucune extraction complète), dans `detect.py` :

**Qualité de la couche texte**

| Mesure | Sert à détecter |
|---|---|
| `chars` par page | page vide → scan |
| `image_area` (surface couverte par des images) | scan pleine page |
| `invisible_share` (texte en mode de rendu 3) | fausse couche texte ajoutée sous une image (scan « OCR-isé ») |
| `cid_share` (mots `(cid:N)`) | police non embarquée, glyphes sans Unicode |
| `garbage_share` (caractères de contrôle / de remplacement) | couche texte corrompue |
| `alpha_share` (part de lettres hors espaces) | couche texte qui n'est pas du texte |

**Complexité de mise en page**

| Mesure | Sert à détecter |
|---|---|
| `columns` (gouttières verticales vides dans la projection horizontale des mots) | corps en 2 colonnes, barre latérale |
| `tables` (`page.find_tables()`) | tableaux à bordures |
| `wide_gap_lines` (lignes avec un grand vide horizontal) | tableaux sans bordures, lignes « libellé … valeur », colonnes dont la gouttière est interrompue |

**Règles, dans l'ordre**

1. `scanned_page_share >= 0.5` → `docling_ocr`
2. `garbled_page_share >= 0.5` → `docling_ocr`
3. au moins une page complexe → `docling`
4. sinon → `classic`

Chaque décision est renvoyée avec une raison lisible (`reason`) et les mesures
brutes (`evidence`), ce qui rend le routage auditable PDF par PDF.

### Garde-fous volontaires

- **Une page presque vide n'est pas un scan.** Une fin de document natif (deuxième
  page avec 40 caractères) n'a pas d'image : elle ne déclenche pas l'OCR. Il faut
  qu'une image couvre réellement la page (`MIN_SCAN_IMAGE_AREA`).
- **Un petit logo ne fait pas un scan.** La surface d'image doit être significative.
- **Un scan gagne toujours** sur la complexité de mise en page : inutile de demander
  à Docling d'analyser la structure de quelque chose que la route numérique ne peut
  pas lire.
- **Escalade après extraction** : si la route choisie rend moins de 50 caractères,
  on passe à `docling_ocr` et on note la raison. Dernier filet de sécurité, utile
  pour les PDF atypiques que les seuils classent mal.

## Seuils

Tous les seuils sont des constantes en tête de `detect.py`, commentées. Ils ont été
calibrés sur les 126 PDF de `cv_benchmark/data/pdfs` (30 CV × 3 mises en page, dont
36 scans), avec ce résultat :

| mise en page | natif | scan |
|---|---|---|
| `one_column` | `classic` (30/30) | `docling_ocr` (12/12) |
| `sidebar` | `docling` (30/30) | `docling_ocr` (12/12) |
| `table` | `docling` (30/30) | `docling_ocr` (12/12) |

126/126 décisions conformes à l'attendu. Ce n'est pas une vérité générale : sur un
autre corpus, relancer `--classify` et vérifier la colonne `raison` avant d'extraire
en masse.

## Tests

```bash
python -m unittest discover -s cv_pipeline/tests -v
```

Les tests couvrent les règles de décision, l'escalade et les cas limites (page vide,
logo, couche invisible, `(cid:)`) sans lancer d'extraction réelle, donc en quelques
millisecondes.

## Limites connues

- **Routage par document, pas par page.** Un PDF mixte (deux pages natives + une page
  scannée) part en `classic` et perd la page scannée. Pour ce cas, extraire les pages
  séparément ou forcer `docling_ocr`.
- **Tableaux sans bordures** : `find_tables()` peut les manquer ; `wide_gap_lines`
  rattrape les cas les plus nets, pas tous.
- **PDF chiffrés / corrompus** : remontés dans `error`, pas de réparation.
- **Docling charge des modèles au premier appel** (table structure) : la première
  extraction d'un lot est plus lente que les suivantes.

## Lien avec `cv_benchmark`

Ce dossier ne remplace pas le benchmark : il réutilise les mêmes moteurs et les
mêmes réglages (RapidOCR PP-OCRv6 `fr`, Docling sans OCR pour la structure) mais les
enchaîne de façon dynamique au lieu de les comparer. Les métriques restent dans
`cv_benchmark/` (`metrics.py`, `05_report.py`) si l'on veut noter les sorties de ce
routeur contre la vérité terrain.
