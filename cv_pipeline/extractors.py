"""Les deux routes d'extraction du routeur.

- ``digital`` : PyMuPDF, couche texte seule. Le PDF a un texte exploitable :
  c'est la route la moins chère et la plus complète — 1.000 de ``field_recall``
  sur les trois mises en page du benchmark, à égalité avec pdfplumber mais 25
  fois plus rapide (``cv_benchmark/results/decision_table.md``).
- ``ocr`` : RapidOCR (PP-OCRv6 ``fr``) sur les pages rendues en images. Seule
  route qui lit un scan : 0.99 de ``field_recall`` sur les scans légers comme
  forts, ~6 s par PDF.

Docling n'est plus une route. Sans OCR il n'ajoute aucun champ à un PDF
numérique pour plus de 500 fois le temps de PyMuPDF ; avec OCR il perd le sidebar
des scans dégradés (colonne latérale prise pour une figure). Mesures et
contre-épreuves : README de ``cv_benchmark``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

# Rendu des pages pour l'OCR : 200 dpi suffit à RapidOCR et reste rapide.
OCR_DPI = 200
# Langue de reconnaissance : PP-OCRv6. Le défaut de RapidOCR est le chinois, qui
# colle les mots latins et casse les accents.
OCR_LANG = "fr"


def extract_digital(path: str | Path) -> str:
    """Couche texte, ligne par ligne, reconstruite à partir des mots PyMuPDF.

    ``page.get_text("text", sort=True)`` recolle parfois deux blocs voisins sans
    espace (« LinkedIn RecruiterAnglais ») : le champ est présent mais collé, et
    la recherche par mot entier le rate. Repasser par les mots garde une espace
    entre eux et rend le même texte que pdfplumber.
    """
    import pymupdf

    lines: list[str] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            key, words = None, []
            for w in page.get_text("words", sort=True):
                if (w[5], w[6]) != key:
                    if words:
                        lines.append(" ".join(words))
                    key, words = (w[5], w[6]), []
                words.append(w[4])
            if words:
                lines.append(" ".join(words))
    return "\n".join(lines).strip()


@lru_cache(maxsize=1)
def _rapidocr():
    """Moteur OCR mémoïsé : le chargement des modèles coûte ~1 s."""
    from rapidocr import RapidOCR

    return RapidOCR(params={
        "Det.lang_type": OCR_LANG,
        "Rec.lang_type": OCR_LANG,
        "Global.log_level": "warning",
    })


def extract_ocr(path: str | Path) -> str:
    """OCR page par page, dans l'ordre des zones détectées."""
    import numpy as np
    from pdf2image import convert_from_path

    engine = _rapidocr()
    lines: list[str] = []
    for image in convert_from_path(str(path), dpi=OCR_DPI):
        result = engine(np.array(image))
        lines.extend(result.txts or ())
    return "\n".join(lines).strip()


EXTRACTORS: dict[str, Callable[[str | Path], str]] = {
    "digital": extract_digital,
    "ocr": extract_ocr,
}
