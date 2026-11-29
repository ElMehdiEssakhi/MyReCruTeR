# Benchmark d'extraction de CV : lib classique vs OCR vs Docling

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
python 04_evaluate.py --family classic   # -> results/results_classic.csv
python 04_evaluate.py --family ocr       # -> results/results_ocr.csv
python 04_evaluate.py --family layout    # -> results/results_layout.csv
python 05_report.py classic              # tableaux -> results/report_classic.md
python 05_report.py all                  # comparaison de toutes les familles
```

Test rapide : `python 04_evaluate.py --family classic --limit 5 --approaches pdfplumber`.
Attention, un `--limit` écrase `results_<famille>.csv` avec un sous-ensemble.

## Cache

Les textes extraits sont écrits dans `results/extracted/<famille>/<approche>/<pdf>.txt`,
avec `times.json` pour les durées et un fichier `.err` en cas d'échec.

- `--use-cache` réutilise les textes existants (et donc aussi les erreurs passées).
- Le cache ne dépend pas de la configuration de l'extracteur : supprimer le dossier de
  l'approche (ou relancer sans `--use-cache`) après avoir modifié un extracteur.

## Données et scans

- `03_make_scans.py` applique le ratio **template par template** (`--no-stratify` pour
  l'ancien comportement global), afin que chaque mise en page soit représentée de façon
  équilibrée.
- La rotation est recadrée sur le canevas d'origine : les scans restent au format A4,
  comme les PDF natifs.
- `--clean` supprime les scans existants avant de régénérer (utile quand le tirage change).

## Famille `layout` (Docling)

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

## Métriques

`cer`, `token_f1`, `field_recall`, `field_recall_fuzzy`, `exp_order`, `n_chars` (voir
`metrics.py`).

Le CER est calculé contre un texte de référence **linéarisé** (ordre du template une
colonne). Il est donc sensible à l'ordre de lecture : les templates `sidebar` et `table`
sont pénalisés même lorsque tous les champs sont extraits. Pour comparer les mises en
page, privilégier `token_f1` et `field_recall`.

## Ajouter un template

Copier `templates/one_column.html`, le modifier, relancer l'étape 2 (nom du fichier =
nom du template), puis relancer les étapes 3 et 4.
