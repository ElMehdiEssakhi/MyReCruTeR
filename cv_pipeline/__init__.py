"""Routeur d'extraction de CV : chaque PDF est envoyé vers la route la moins
coûteuse qui peut le lire correctement.

- ``classic``    : pdfplumber (couche texte propre, mise en page linéaire)
- ``docling``    : Docling sans OCR (couche texte propre, mise en page complexe)
- ``docling_ocr``: Docling + RapidOCR français (scan ou couche texte inutilisable)
"""
from .detect import Analysis, PageFeatures, analyze, decide, page_features
from .extractors import EXTRACTORS
from .pipeline import ROUTES, Result, classify, run

__all__ = [
    "Analysis", "PageFeatures", "analyze", "decide", "page_features",
    "EXTRACTORS", "ROUTES", "Result", "classify", "run",
]
