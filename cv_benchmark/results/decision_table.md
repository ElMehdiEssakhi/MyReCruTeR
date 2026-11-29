# Table de décision : quel outil pour quelle entrée ?

Classement par `field_recall`, départage `token_f1` puis temps d'extraction. Une approche doit couvrir 100% des PDF d'une cellule pour être classable (voir « Données manquantes »).

Les cellules sont des moyennes par (type d'entrée × mise en page). `field_recall` et `token_f1` sont insensibles à l'ordre de lecture ; `cer` ne l'est pas et pénalise structurellement `sidebar`/`table`.

## Vue d'ensemble

| entrée     | one_column                                 | sidebar                                       | table                                      |
|:-----------|:-------------------------------------------|:----------------------------------------------|:-------------------------------------------|
| digital    | **pymupdf**<br>1.000 · 0.0 s · 3 à égalité | **pdfplumber**<br>1.000 · 0.2 s · 2 à égalité | **pymupdf**<br>1.000 · 0.0 s · 3 à égalité |
| scan_light | **rapidocr**<br>0.989 · 5.9 s              | **rapidocr**<br>0.994 · 6.0 s                 | **docling_rapidocr**<br>0.995 · 10.5 s     |
| scan_heavy | **rapidocr**<br>1.000 · 5.6 s              | **rapidocr**<br>0.992 · 5.9 s                 | **docling_rapidocr**<br>0.976 · 15.3 s     |

## Synthèse

- **digital** : `pymupdf` 2/3, `pdfplumber` 1/3
- **scan_light** : `rapidocr` 2/3, `docling_rapidocr` 1/3
- **scan_heavy** : `rapidocr` 2/3, `docling_rapidocr` 1/3

## Détail par cellule

### digital × one_column — 30 PDF

Gagnant : **pymupdf** (`field_recall` = 1.000, 0.0 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche       |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:---------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **pymupdf**    |              1 |      0.933 |                    1 | 0.083 |     0.047 | 30/30        |         0 |       0 |
|      2 | pdfplumber     |              1 |      0.933 |                    1 | 0.083 |     0.159 | 30/30        |         0 |       0 |
|      3 | docling_no_ocr |              1 |      0.933 |                    1 | 0.083 |     3.56  | 30/30        |         0 |       0 |

### digital × sidebar — 30 PDF

Gagnant : **pdfplumber** (`field_recall` = 1.000, 0.2 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche       |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:---------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **pdfplumber** |          1     |      0.911 |                    1 | 0.285 |     0.157 | 30/30        |         0 |       0 |
|      2 | docling_no_ocr |          1     |      0.911 |                    1 | 0.342 |     2.109 | 30/30        |         0 |       0 |
|      3 | pymupdf        |          0.991 |      0.909 |                    1 | 0.284 |     0.04  | 30/30        |         0 |       0 |

### digital × table — 30 PDF

Gagnant : **pymupdf** (`field_recall` = 1.000, 0.0 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche       |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:---------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **pymupdf**    |              1 |      0.925 |                    1 | 0.21  |     0.039 | 30/30        |         0 |       0 |
|      2 | pdfplumber     |              1 |      0.925 |                    1 | 0.21  |     0.175 | 30/30        |         0 |       0 |
|      3 | docling_no_ocr |              1 |      0.921 |                    1 | 0.287 |     5.144 | 30/30        |         0 |       0 |

### scan_light × one_column — 7 PDF

Gagnant : **rapidocr** (`field_recall` = 0.989, 5.9 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche         |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:-----------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **rapidocr**     |          0.989 |      0.918 |                1     | 0.08  |     5.927 | 7/7          |         0 |       0 |
|      2 | docling_rapidocr |          0.988 |      0.895 |                1     | 0.103 |     6.087 | 7/7          |         0 |       0 |
|      3 | tesseract        |          0.968 |      0.897 |                0.978 | 0.099 |     2.963 | 7/7          |         0 |       0 |
|      4 | easyocr          |          0.941 |      0.879 |                0.994 | 0.087 |    31.095 | 7/7          |         0 |       0 |

### scan_light × sidebar — 6 PDF

Gagnant : **rapidocr** (`field_recall` = 0.994, 6.0 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche         |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:-----------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **rapidocr**     |          0.994 |      0.922 |                1     | 0.26  |     5.984 | 6/6          |         0 |       0 |
|      2 | tesseract        |          0.981 |      0.892 |                0.981 | 0.304 |     3.028 | 6/6          |         0 |       0 |
|      3 | easyocr          |          0.962 |      0.9   |                1     | 0.263 |    31.451 | 6/6          |         0 |       0 |
|      4 | docling_rapidocr |          0.897 |      0.877 |                0.915 | 0.29  |     6.786 | 6/6          |         0 |       0 |

### scan_light × table — 6 PDF

Gagnant : **docling_rapidocr** (`field_recall` = 0.995, 10.5 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche             |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:---------------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **docling_rapidocr** |          0.995 |      0.89  |                 1    | 0.301 |    10.519 | 6/6          |         0 |       0 |
|      2 | tesseract            |          0.991 |      0.91  |                 1    | 0.239 |     2.97  | 6/6          |         0 |       0 |
|      3 | rapidocr             |          0.977 |      0.898 |                 0.99 | 0.191 |     6.412 | 6/6          |         0 |       0 |
|      4 | easyocr              |          0.943 |      0.898 |                 1    | 0.199 |    35.929 | 6/6          |         0 |       0 |

### scan_heavy × one_column — 5 PDF

Gagnant : **rapidocr** (`field_recall` = 1.000, 5.6 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche         |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:-----------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **rapidocr**     |          1     |      0.926 |                1     | 0.085 |     5.614 | 5/5          |         0 |       0 |
|      2 | docling_rapidocr |          0.99  |      0.915 |                1     | 0.194 |     8.479 | 5/5          |         0 |       0 |
|      3 | tesseract        |          0.87  |      0.857 |                0.942 | 0.16  |     3.014 | 5/5          |         0 |       0 |
|      4 | easyocr          |          0.778 |      0.755 |                0.874 | 0.119 |    31.372 | 5/5          |         0 |       0 |

### scan_heavy × sidebar — 6 PDF

Gagnant : **rapidocr** (`field_recall` = 0.992, 5.9 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche         |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:-----------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **rapidocr**     |          0.992 |      0.906 |                0.992 | 0.267 |     5.85  | 6/6          |         0 |       0 |
|      2 | docling_rapidocr |          0.787 |      0.887 |                0.787 | 0.327 |     5.843 | 6/6          |         0 |       0 |
|      3 | easyocr          |          0.557 |      0.685 |                0.703 | 0.314 |    30.408 | 6/6          |         0 |       0 |
|      4 | tesseract        |          0.489 |      0.765 |                0.489 | 0.362 |     2.775 | 6/6          |         0 |       0 |

### scan_heavy × table — 6 PDF

Gagnant : **docling_rapidocr** (`field_recall` = 0.976, 15.3 s/PDF)

Classement par `field_recall` ; départage `token_f1` puis temps.

|   rang | approche             |   field_recall |   token_f1 |   field_recall_fuzzy |   cer |   temps_s | couverture   |   erreurs |   vides |
|-------:|:---------------------|---------------:|-----------:|---------------------:|------:|----------:|:-------------|----------:|--------:|
|      1 | **docling_rapidocr** |          0.976 |      0.891 |                0.994 | 0.354 |    15.273 | 6/6          |         0 |       0 |
|      2 | rapidocr             |          0.976 |      0.889 |                0.994 | 0.231 |     6.08  | 6/6          |         0 |       0 |
|      3 | tesseract            |          0.882 |      0.859 |                0.904 | 0.23  |     2.938 | 6/6          |         0 |       0 |
|      4 | easyocr              |          0.511 |      0.583 |                0.676 | 0.305 |    34.538 | 6/6          |         0 |       0 |

## Données manquantes

Aucune : toutes les approches couvrent tous les PDF de leur cellule.
