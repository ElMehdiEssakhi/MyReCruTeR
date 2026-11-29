"""Routeur d'extraction de CV : chaque PDF est envoyé vers la route la moins
coûteuse qui peut le lire correctement.

- ``digital`` : PyMuPDF, couche texte seule. Un PDF numérique se lit à 1.000 de
  ``field_recall`` sur les trois mises en page du benchmark, sans OCR.
- ``ocr``     : RapidOCR français sur les pages rendues en images. Seule route
  qui lit un scan (0.99 de ``field_recall``, scans légers comme forts).
"""
from .detect import Analysis, PageFeatures, analyze, decide, page_features
from .extractors import EXTRACTORS
from .pipeline import ROUTES, Result, classify, run

__all__ = [
    "Analysis", "PageFeatures", "analyze", "decide", "page_features",
    "EXTRACTORS", "ROUTES", "Result", "classify", "run",
]
