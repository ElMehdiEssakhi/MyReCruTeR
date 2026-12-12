# `cv_pipeline` — routage dynamique de l'extraction

Chaque document (PDF ou image) est envoyé vers la route **la moins coûteuse qui
peut le lire correctement**. Aucune décision n'est codée en dur par fichier : pour
un PDF, tout est calculé à partir du PDF lui-même, page par page.

| Situation détectée | Route | Ce qui est utilisé | Coût |
|---|---|---|---|
| Couche texte exploitable (mise en page simple ou complexe) | `digital` | PyMuPDF, **OCR désactivé** | ~0,3 s |
| Pas de couche texte exploitable (scan, couche invisible, glyphes) | `ocr` | RapidOCR PP-OCRv6 **fr** | ~5–8 s |
| Fichier image (`.jpg`, `.png`, `.webp`, `.tif`…) | `ocr` | Pillow (rotation EXIF) + RapidOCR | ~2–8 s |

L'idée directrice : l'OCR est le seul moyen de lire une image, mais il ne fait que
dégrader un PDF numérique. Deux routes suffisent, et chacune est le meilleur moteur
mesuré pour son entrée dans `cv_benchmark/results/decision_table.md` :

- **numérique** : `pymupdf` est à 1.000 de `field_recall` sur les trois mises en
  page, à égalité avec `pdfplumber`, mais 25 fois plus rapide (0,006 s contre
  0,164 s par PDF hors démarrage à froid) ;
- **scan** : `rapidocr` gagne 4 cellules sur 6 et n'est jamais loin derrière
  (0.976 à 0.994).

Docling n'est plus une route. Sans OCR il n'ajoute aucun champ à un PDF numérique
pour plus de 500 fois le temps de PyMuPDF ; avec OCR il perd le sidebar des scans
dégradés (colonne latérale classée comme figure). Mesures et contre-épreuves :
`cv_benchmark/README.md`.

## Utilisation

```bash
# 1. Auditer les décisions, sans rien extraire (rapide : ~1 s pour 126 PDF)
python -m cv_pipeline.cli cv_benchmark/data/pdfs --classify

# 2. Extraire un dossier ou des fichiers (PDF et images mélangés)
python -m cv_pipeline.cli mes_cv --out out
python -m cv_pipeline.cli cv_001.pdf photo.jpg capture.webp --out out --csv out/routes.csv

# 3. Forcer une route (comparaison, ou PDF mal classé)
python -m cv_pipeline.cli cv.pdf --force ocr
```

Sortie : un `.txt` (texte extrait) et un `.json` (route, raison, mesures, durée) par
document, plus éventuellement un CSV récapitulatif.

En Python :

```python
from cv_pipeline import run

result = run("cv.pdf")      # ou "photo.jpg", "capture.png", "scan.webp"
print(result.route, result.chars, result.reason)
print(result.text)
```

`run` ne lève pas : les erreurs sont dans `result.error`, et une escalade éventuelle
est tracée dans `result.fallbacks` / `result.notes`.

## Comment la décision est prise

Pour un PDF, tout est mesuré avec PyMuPDF (aucune extraction complète), dans
`detect.py`. Un fichier image ne passe pas par ces mesures : il n'a pas de couche
texte, donc il part directement en `ocr`.

**Qualité de la couche texte — c'est elle qui décide**

| Mesure | Sert à détecter |
|---|---|
| `chars` par page | page vide → scan |
| `image_area` (surface couverte par des images) | scan pleine page |
| `invisible_share` (texte en mode de rendu 3) | fausse couche texte ajoutée sous une image (scan « OCR-isé ») |
| `cid_share` (mots `(cid:N)`) | police non embarquée, glyphes sans Unicode |
| `garbage_share` (caractères de contrôle / de remplacement) | couche texte corrompue |
| `alpha_share` (part de lettres hors espaces) | couche texte qui n'est pas du texte |

**Complexité de mise en page — elle est reportée, elle ne route plus**

| Mesure | Signalé comme |
|---|---|
| `columns` (gouttières verticales vides dans la projection horizontale des mots) | corps en 2 colonnes, barre latérale |
| `tables` (`page.find_tables()`) | tableaux à bordures |
| `wide_gap_lines` (lignes avec un grand vide horizontal) | tableaux sans bordures, lignes « libellé … valeur », colonnes dont la gouttière est interrompue |

Une couche texte propre reste complète même en deux colonnes : envoyer ces PDF vers
une reconstruction de structure coûtait du temps sans gagner un champ. La complexité
apparaît donc dans `kind` (`digital_complex` au lieu de `digital_simple`) et dans
`reason`, pour signaler un ordre de lecture probablement imparfait à l'œil humain.

**Règles, dans l'ordre**

1. fichier image → `ocr` (aucune mesure : pas de couche texte)
2. `scanned_page_share >= 0.5` → `ocr`
3. `garbled_page_share >= 0.5` → `ocr`
4. sinon → `digital` (`kind` = `digital_complex` si une page est complexe)

Chaque décision est renvoyée avec une raison lisible (`reason`) et les mesures
brutes (`evidence`), ce qui rend le routage auditable document par document.

### Garde-fous volontaires

- **Une page presque vide n'est pas un scan.** Une fin de document natif (deuxième
  page avec 40 caractères) n'a pas d'image : elle ne déclenche pas l'OCR. Il faut
  qu'une image couvre réellement la page (`MIN_SCAN_IMAGE_AREA`).
- **Un petit logo ne fait pas un scan.** La surface d'image doit être significative.
- **Un scan gagne toujours** sur la complexité de mise en page : inutile de mesurer
  la structure de quelque chose que la couche texte ne peut pas lire.
- **Escalade après extraction** : si la route choisie rend moins de 50 caractères,
  on passe à `ocr` et on note la raison. Dernier filet de sécurité, utile pour les
  PDF atypiques que les seuils classent mal.

## Seuils

Tous les seuils sont des constantes en tête de `detect.py`, commentées. Ils ont été
calibrés sur les 126 PDF de `cv_benchmark/data/pdfs` (30 CV × 3 mises en page, dont
36 scans), avec ce résultat :

| mise en page | natif (90) | scan (36) |
|---|---|---|
| `one_column` | `digital` (30/30) | `ocr` (12/12) |
| `sidebar` | `digital` (30/30) | `ocr` (12/12) |
| `table` | `digital` (30/30) | `ocr` (12/12) |

126/126 décisions conformes à l'attendu. Ce n'est pas une vérité générale : sur un
autre corpus, relancer `--classify` et vérifier la colonne `raison` avant d'extraire
en masse.

## Qualité bout en bout

Mêmes 126 PDF passés dans le routeur, sorties notées avec
`cv_benchmark/metrics.py` (`field_recall` moyen, temps moyen par PDF) :

| mise en page | natif → `digital` | scan léger → `ocr` | scan fort → `ocr` |
|---|---|---|---|
| `one_column` | 1.000 · 0,3 s | 0.989 · 5,2 s | 1.000 · 5,1 s |
| `sidebar` | 1.000 · 0,3 s | 0.994 · 5,2 s | 0.992 · 5,1 s |
| `table` | 1.000 · 0,3 s | 0.977 · 5,2 s | 0.976 · 5,1 s |

Aucune erreur d'extraction, `exp_order` = 1.0 partout. C'est exactement la ligne
`pymupdf` / `rapidocr` du tableau de décision : le routeur ne fait pas perdre de
qualité par rapport au meilleur moteur de chaque condition.

## Ordre de lecture (deux colonnes)

Les deux routes rendent une ligne visuelle par boîte, triée de haut en bas. Sur une
CV à bandeau latéral, les lignes du corps et celles du bandeau alternent donc dans
la sortie — le texte est complet mais illisible pour la suite. `layout.py` corrige
l'ordre à partir des boîtes déjà calculées, sans ré-OCRer ni relire le PDF :

1. on cherche la gouttière verticale qui sépare deux colonnes, en essayant toutes
   les coupures situées entre deux bords de boîte ;
2. on retient celle qui **maximise le texte du côté le plus pauvre** — un rail de
   dates ne pèse que quelques caractères et perd donc l'arbitrage ;
3. on émet la colonne principale d'abord, le bandeau ensuite ; les lignes pleine
   largeur (nom, titre) restent à leur hauteur en tête de colonne principale.

Cinq refus valent mieux qu'un mauvais découpage : bande latérale de moins de 20 %
de la largeur, colonne de moins de 8 % des caractères, colonne faite de dates,
colonne qui partage ses lignes de base avec le corps, ou plus de 5 % de lignes qui
enjambent la coupure (le flux passe alors d'une colonne à l'autre). Sur les 90 PDF
natifs du benchmark, un bandeau plafonne à un quart de lignes alignées sur le corps,
une CV en tableau en démarre à un tiers : chaque cellule de gauche s'aligne sur sa
cellule de droite. Sans gouttière retenue, l'ordre d'origine est rendu tel quel : un
document linéaire ne change pas d'un caractère.

Cas limites : deux colonnes de corps de texte sont traitées comme un bandeau (l'une
après l'autre) ; une CV à trois colonnes n'est découpée qu'une fois, donc le rail de
dates reste dans sa colonne ; une boîte qui fusionne déjà deux colonnes n'est pas
scindée ; une CV mise en tableau n'est pas réordonnée.

## Tests

```bash
python -m unittest discover -s cv_pipeline/tests -v
```

Les tests couvrent les règles de décision, l'escalade, les cas limites (page vide,
logo, couche invisible, `(cid:)`), le routage des images et l'ordre de lecture
(bandeau à gauche ou à droite, rail de dates, cellules de tableau alignées, en-tête
pleine largeur) — sans lancer d'extraction réelle, donc en quelques millisecondes.

## Limites connues

- **Une image = un document.** Un CV photographié en plusieurs fichiers (`30.jpg`,
  `30_1.jpg`) n'est pas regroupé automatiquement : traiter les images séparément,
  ou les assembler en PDF / TIFF multi-pages.
- **Routage par document, pas par page.** Un PDF mixte (deux pages natives + une page
  scannée) part en `digital` et perd la page scannée. Pour ce cas, extraire les pages
  séparément ou forcer `--force ocr`.
- **Tableaux sans bordures** : `find_tables()` peut les manquer ; `wide_gap_lines`
  les signale, mais l'extraction ne les reconstitue pas — `digital` rend le texte
  dans l'ordre des mots, pas des cellules.
- **Ordre de lecture : deux colonnes au plus.** Le découpage est unique et non
  récursif. Une boîte qui fusionne déjà deux colonnes (ligne de gauche et ligne de
  droite lues d'un seul tenant) n'est pas scindée : elle reste telle quelle dans la
  colonne principale.
- **PDF chiffrés / corrompus** : remontés dans `error`, pas de réparation.
- **RapidOCR charge ses modèles au premier appel** (~1 s) : la première extraction
  d'un lot est plus lente que les suivantes.

## Lien avec `cv_benchmark`

Ce dossier ne remplace pas le benchmark : il réutilise les mêmes moteurs et les
mêmes réglages (RapidOCR PP-OCRv6 `fr`, PyMuPDF avec reconstruction par mots) mais
les enchaîne au lieu de les comparer. La route `digital` correspond à l'approche
`pymupdf` de `cv_benchmark/results/decision_table.md`, la route `ocr` à `rapidocr`.
Les métriques restent dans `cv_benchmark/` (`metrics.py`, `05_report.py`).
