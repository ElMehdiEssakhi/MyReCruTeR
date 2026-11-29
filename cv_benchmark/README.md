# Benchmark d'extraction de CV : par moteur et par condition d'entrée

## Installation

Les dépendances Python sont déclarées uniquement dans `pyproject.toml` (à la racine du dépôt).

```bash
uv sync                 # depuis la racine du dépôt
```

Sans `uv` : `pip install -e .` depuis la racine.

Dépendances système :

```bash
# Linux (Debian/Ubuntu)
sudo apt install tesseract-ocr tesseract-ocr-fra poppler-utils libpango-1.0-0 libpangoft2-1.0-0
```

Windows/macOS : installer Tesseract (avec le pack `fra`) et Poppler, puis les ajouter au PATH.
WeasyPrint a besoin de Pango (voir la doc WeasyPrint pour votre OS).
Sous Windows, installer MSYS2 avec les options par défaut, puis dans le shell UCRT64 :

```bash
pacman -S mingw-w64-ucrt-x86_64-pango
```

> Le chemin de Tesseract est actuellement codé en dur dans `extractors.py`
> (`TESSERACT_EXE`). Adapter cette constante si l'installation n'est pas au chemin par défaut.

> Pack français sans droits admin : placer `fra.traineddata` (et `eng.traineddata`)
> dans `cv_benchmark/tessdata/`. Ce dossier est utilisé automatiquement par les
> extracteurs Tesseract s'il contient `fra.traineddata` ; sinon le `tessdata` système
> est utilisé. Modèles : https://github.com/tesseract-ocr/tessdata_fast (variante
> utilisée par l'installation Windows standard).

### Moteurs OCR

| approche    | moteur                                   | modèle / langue                     |
|:------------|:-----------------------------------------|:------------------------------------|
| `tesseract` | Tesseract 5 (via `pytesseract`)          | `fra+eng` (tessdata local)          |
| `easyocr`   | EasyOCR (PyTorch, CPU)                   | `["fr", "en"]`                      |
| `rapidocr`  | RapidOCR / ONNX Runtime (PP-OCRv6)       | `fr` (détection et reconnaissance)  |

`rapidocr` utilise le paquet `rapidocr` (≥ 3), qui télécharge ses modèles au premier
lancement. L'ancien paquet `rapidocr_onnxruntime` embarquait un modèle **chinois**
(PP-OCRv4) : il collait les mots latins (`EXPERIENCEPROFESSIONNELLE`) et faussait les
scores, il a donc été remplacé.

EasyOCR télécharge aussi ses modèles au premier lancement ; sous Windows, ce download
affiche une barre de progression Unicode et échoue en console cp1252. Lancer une fois
`python -X utf8 -c "from extractors import easyocr_"` (ou tout script qui appelle
EasyOCR) en **mode UTF-8** pour remplir le cache, ensuite les runs normaux réutilisent
les modèles.

## Exécution

```bash
python 01_generate_data.py --n 30        # vérité terrain JSON
python 02_generate_pdfs.py               # PDF natifs (1 par CV x template)
python 03_make_scans.py --ratio 0.4      # faux scans (échantillonnage par template)

# Par moteur
python 04_evaluate.py --family classic   # -> results/results_classic.csv
python 04_evaluate.py --family ocr       # -> results/results_ocr.csv
python 04_evaluate.py --family layout    # -> results/results_layout.csv
python 05_report.py classic              # tableaux -> results/report_classic.md
python 05_report.py all                  # comparaison de toutes les familles

# Par condition d'entrée (réutilise les caches ci-dessus)
python 04_evaluate.py --family digital --use-cache   # -> results/results_digital.csv
python 04_evaluate.py --family scan --use-cache      # -> results/results_scan.csv
python 06_decision_table.py             # -> results/decision_table.md (+ .csv)
```

Test rapide : `python 04_evaluate.py --family classic --limit 5 --approaches pdfplumber`.
Attention, un `--limit` écrase `results_<famille>.csv` avec un sous-ensemble.

## Cache

Les textes extraits sont écrits dans `results/extracted/<famille>/<approche>/<pdf>.txt`,
avec `times.json` pour les durées et un fichier `.err` en cas d'échec.

- `--use-cache` réutilise les textes existants (et donc aussi les erreurs passées).
- `--use-cache` réutilise aussi le cache d'une **autre famille** pour la même approche :
  `digital` reprend `pymupdf`/`pdfplumber` de `classic`, `scan` reprend les trois moteurs
  OCR de `ocr` et `docling_rapidocr` de `layout`. Seul ce qui n'existe nulle part est
  recalculé (Docling sans OCR pour `digital`, Docling+RapidOCR si `layout` ne l'a pas
  encore produit). Les fichiers sont copiés dans le cache de la famille courante, et la
  console indique `(cache <famille>)` pour chaque reprise.
- Le cache ne dépend pas de la configuration de l'extracteur : supprimer le dossier de
  l'approche (ou relancer sans `--use-cache`) après avoir modifié un extracteur. Une
  reprise inter-familles hérite de la même limite.

## Données et scans

- `03_make_scans.py` applique le ratio **template par template** (`--no-stratify` pour
  l'ancien comportement global), afin que chaque mise en page soit représentée de façon
  équilibrée.
- La rotation est recadrée sur le canevas d'origine : les scans restent au format A4,
  comme les PDF natifs.
- `--clean` supprime les scans existants avant de régénérer (utile quand le tirage change).

## Familles par moteur (`classic`, `ocr`, `layout`)

Ces familles répondent à « quel moteur est le meilleur ». Elles restent la matière
première : les familles par condition d'entrée s'appuient sur leurs caches.

### `layout` (Docling)

Elle évalue **tous** les PDF (natifs + scans) avec cinq approches : `docling_easyocr`,
`docling_tesseract`, `docling_rapidocr`, plus `best_classic` (pdfplumber) et `best_ocr`
(rapidocr, meilleur moteur OCR mesuré).

Les langues doivent être explicites côté Docling : `EasyOcrOptions(lang=["fr", "en"])`,
`TesseractCliOcrOptions(lang=["fra", "eng"])` et `RapidOcrOptions(lang=["fr"])`. Le
défaut de Docling pour RapidOCR est `["ch"]` (modèle chinois) : sans le `lang="fr"`
explicite, l'extraction est correcte techniquement mais collée/mal accentuée en
français, ce qui fausse la comparaison avec les autres pipelines.

Docling est lent sur CPU (heures pour 126 PDF × 3 moteurs) : lancer en arrière-plan et
reprendre avec `--use-cache` en cas d'interruption.

## Familles par condition d'entrée (`digital`, `scan`)

Ces familles répondent à « quel outil pour **ce** document ? » et non « quel moteur
gagne en moyenne ». Une cellule = (type d'entrée × mise en page) :

| type d'entrée | `kind` des PDF        | mise en page                  |
|:--------------|:----------------------|:------------------------------|
| `digital`     | `native` (couche texte) | `one_column`, `sidebar`, `table` |
| `scan_light`  | `scan_light`          | `one_column`, `sidebar`, `table` |
| `scan_heavy`  | `scan_heavy`          | `one_column`, `sidebar`, `table` |

| famille   | candidats                                                          | PDF évalués |
|:----------|:-------------------------------------------------------------------|:------------|
| `digital` | `pymupdf`, `pdfplumber`, `docling_no_ocr`                          | 90 natifs   |
| `scan`    | `tesseract`, `rapidocr`, `easyocr`, `docling_rapidocr`             | 36 scans    |

`docling_no_ocr` est Docling avec `do_ocr = False` : il reconstruit l'ordre de lecture
et les tableaux à partir de la couche texte, sans OCR. Les deux familles réutilisent les
extractions déjà faites par `classic`/`ocr`/`layout` (voir « Cache ») : elles ne coûtent
que ce qui manque, soit Docling sans OCR sur 90 natifs et Docling+RapidOCR sur 36 scans.

## Table de décision (étape 6)

`06_decision_table.py` lit `results_digital.csv` + `results_scan.csv`, moyenne chaque
approche par cellule, et désigne un gagnant : meilleur `field_recall`, départage
`token_f1` puis temps d'extraction. Sorties : `results/decision_table.md` (lisible) et
`results/decision_table.csv` (une ligne par approche et par cellule, avec rangs).

```bash
python 06_decision_table.py                       # les deux conditions
python 06_decision_table.py --arm scan            # -> decision_table_scan.md
python 06_decision_table.py --metric field_recall_fuzzy
python 06_decision_table.py --metric cer          # plus bas = mieux
```

Règles de lecture :

- la métrique est une **moyenne par cellule**, jamais un score global : un moteur peut
  gagner une cellule et s'effondrer sur la suivante ;
- `N à égalité` dans la vue d'ensemble signale que plusieurs approches ont le même score
  et que le gagnant n'est départagé que par le temps : la cellule est **saturée**, le
  choix se fait sur le coût, pas sur la qualité ;
- une approche qui ne couvre pas 100 % des PDF d'une cellule (`--min-coverage`, 1.0 par
  défaut) est affichée mais exclue du classement, et listée dans « Données manquantes » ;
- `--arm` écrit un fichier suffixé pour ne pas écraser la table complète.

### Résultat sur ce corpus (30 CV, 36 scans)

| entrée     | one_column                    | sidebar                         | table                                  |
|:-----------|:------------------------------|:--------------------------------|:---------------------------------------|
| digital    | **pymupdf** 1.000 (0,01 s)    | **pymupdf** 1.000 (0,01 s)      | **pymupdf** 1.000 (0,01 s)             |
| scan_light | **rapidocr** 0.989 (5,9 s)    | **rapidocr** 0.994 (6,0 s)      | **docling_rapidocr** 0.995 (10,5 s)    |
| scan_heavy | **rapidocr** 1.000 (5,6 s)    | **rapidocr** 0.992 (5,9 s)      | **docling_rapidocr** 0.976 (15,3 s)    |

Ce que la table dit, et ce qu'elle ne dit pas :

- **Numérique : le moins cher gagne.** Les trois candidats trouvent tous les champs
  (`field_recall` 1.000 sur les 90 PDF), et `pymupdf` égale `pdfplumber` sur le
  `token_f1` (0.9230) comme sur le CER (0.19) : le temps tranche, `pymupdf` gagne les
  3 cellules (0,006 s contre 0,164 s par PDF). Docling sans OCR coûte 22 fois
  `pdfplumber` et plus de 500 fois `pymupdf` sans gagner une seule cellule : sur ce
  corpus de CV d'une page à couche texte propre, il ne sert à rien.

  ⚠️ `pymupdf` n'atteint 1.000 que depuis que le texte est reconstruit ligne par ligne
  à partir de `page.get_text("words", sort=True)`. L'ancien `get_text("text", sort=True)`
  recollait parfois deux blocs voisins sans espace (« LinkedIn RecruiterAnglais ») et
  perdait 8 champs sur les 30 `sidebar` — un artefact de jointure, pas une perte de
  texte : `"text"` sans tri, `"blocks"` et `"words"` rendent tous 1.000 sur ces 8 cas.
- **Scan : `rapidocr` par défaut.** Il gagne 4 cellules sur 6 et n'est jamais loin.
  Docling+RapidOCR ne passe devant que sur les `table` (+0,018 en scan léger, égalité en
  scan fort départagée au `token_f1`), pour 1,7 à 2,5 fois le temps.
- **Docling OCR n'est pas un refuge.** Sur `scan_heavy × sidebar`, il tombe à 0.787
  contre 0.992 pour `rapidocr` : le modèle de structure perd du texte quand l'image est
  très dégradée (mécanisme vérifié ci-dessous). Ne pas router un sidebar scanné vers
  Docling.
- `tesseract` est deux fois plus rapide que `rapidocr` (≈3 s contre 6 s). Sur les scans
  légers il est à 1 à 2 points, et même devant sur `table` (0.991 contre 0.977) ; sur
  les scans fortement dégradés il décroche (0.870, 0.882) et s'effondre sur `sidebar`
  (0.489 contre 0.992). `easyocr` est le plus lent et le plus faible : à écarter.

### Vérifié : la perte de Docling sur `sidebar` n'est pas l'export Markdown

7 des 36 scans contiennent le commentaire `<!-- image -->` et concentrent toute la perte :
`field_recall` moyen **0.740** contre **0.987** pour les 29 autres. Ce sont exactement les
scans `sidebar` (5 des 6 scans forts, 2 des 6 scans légers). Sur une image dégradée, le
modèle de mise en page de Docling prend la colonne latérale teintée pour une **figure**.
Docling n'attache pas de texte aux cellules `picture` : le sidebar n'entre jamais dans le
document, et `export_to_markdown()` n'en laisse qu'un `<!-- image -->`.

Deux contre-épreuves sur `cv_021` (scan fort × sidebar) :

- **Ce n'est pas le sérialiseur.** `export_to_text()` du même `DoclingDocument` perd le
  même contenu (téléphone, ville, `Docker`, `PostgreSQL`, `TensorFlow`, `Anglais`) et ne
  laisse aucun placeholder : l'export Markdown est plus bavard, pas plus destructeur. Les
  90 PDF numériques, avec le même balisage (`##`, `|`), sont à 1.000 partout.
- **Ce n'est pas la couverture OCR.** `mode=OcrMode.FULL_PAGE` (remplaçant de
  `force_full_page_ocr`, déprécié en Docling 2.151) donne 0.740 → 0.733 sur les 7
  documents, placeholder intact, et ne change rien au témoin sans marqueur (1.000) :
  l'OCR lit bien le sidebar, c'est l'affectation texte → boîte de mise en page qui le
  jette.

Conséquence pratique : `<!-- image -->` est un **signal de routage fiable** (7/7 sur les
documents touchés, 0/29 sur les autres). Si un `docling_*` le renvoie, la sortie est
tronquée : basculer sur `rapidocr`. Le format Markdown est ici un atout, il rend la panne
visible là où `export_to_text()` la masque.

## Métriques

`cer`, `token_f1`, `field_recall`, `field_recall_fuzzy`, `exp_order`, `n_chars` (voir
`metrics.py`).

Le CER est calculé contre un texte de référence **linéarisé** (ordre du template une
colonne). Il est donc sensible à l'ordre de lecture : les templates `sidebar` et `table`
sont pénalisés même lorsque tous les champs sont extraits. Pour comparer les mises en
page, privilégier `token_f1` et `field_recall`.

Docling exporte en **Markdown** (`#` de titres, `|` de tableaux, en-têtes répétés),
contrairement aux libs classiques et aux OCR qui rendent du texte brut. `common.normalize`
neutralise les puces, les `|` et les lignes de séparation, donc `field_recall` et
`token_f1` restent comparables ; le CER, lui, est mécaniquement plus élevé pour Docling
(0.34 contre 0.28 sur `digital × sidebar`, à champs identiques). Comparer Docling au
reste sur `field_recall`/`token_f1`, pas sur le CER.

Seul artefact de format qui échappe à `normalize` : le commentaire `<!-- image -->`
(voir ci-dessus), qui ajoute un token « image » à l'hypothèse. Le retirer vaut ≈+0.009 de
`token_f1` et −0.002 de CER sur les 7 documents concernés, sans toucher `field_recall` ni
aucun classement.

## Ajouter un template

Copier `templates/one_column.html`, le modifier, relancer l'étape 2 (nom du fichier =
nom du template), puis relancer les étapes 3 et 4, et enfin `06_decision_table.py`.
