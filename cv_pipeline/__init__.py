"""Routeur d'extraction de CV : chaque document est envoyé vers la route la moins
coûteuse qui peut le lire correctement.

- ``digital`` : PyMuPDF, couche texte seule. Un PDF numérique se lit à 1.000 de
  ``field_recall`` sur les trois mises en page du benchmark, sans OCR.
- ``ocr``     : RapidOCR français sur les pages rendues en images. Seule route
  qui lit un scan (0.99 de ``field_recall``, scans légers comme forts) et les
  fichiers image (`.jpg`, `.png`, `.webp`, `.tif`).
"""
from .detect import (Analysis, PageFeatures, analyze, decide, image_analysis,
                     is_image, page_features)
from .extractors import EXTRACTORS
from .pipeline import ROUTES, Result, classify, run

__all__ = [
    "Analysis", "PageFeatures", "analyze", "decide", "image_analysis",
    "is_image", "page_features", "EXTRACTORS", "ROUTES", "Result", "classify",
    "run",
]
