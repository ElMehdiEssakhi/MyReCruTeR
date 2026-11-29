"""Les trois routes d'extraction utilisées par le routeur.

- ``classic``     : pdfplumber, quand la couche texte est propre et linéaire.
- ``docling``     : Docling sans OCR, quand la mise en page est complexe mais que
                    la couche texte est fiable (l'OCR ne ferait que dégrader).
- ``docling_ocr`` : Docling + RapidOCR (PP-OCRv6 français), quand il n'y a pas de
                    couche texte exploitable (scan, couche invisible ou corrompue).

Les convertisseurs Docling sont coûteux à construire (chargement de modèles) : ils
sont mémoïsés, un par route.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

# Langue de reconnaissance : PP-OCRv6. Le défaut de Docling est le chinois, qui
# colle les mots latins et casse les accents.
RAPIDOCR_LANG = "fr"


def extract_classic(path: str | Path) -> str:
    """Extraction linéaire de la couche texte (pdfplumber)."""
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages).strip()


@lru_cache(maxsize=1)
def _docling_no_ocr():
    """Docling orienté structure, sans OCR (la couche texte est réutilisée)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


@lru_cache(maxsize=1)
def _docling_ocr():
    """Docling + RapidOCR français : la seule route qui lit une image."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    opts.ocr_options = RapidOcrOptions(lang=[RAPIDOCR_LANG])
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def extract_docling(path: str | Path) -> str:
    """Conversion Docling sans OCR, exportée en Markdown (ordre de lecture)."""
    return _docling_no_ocr().convert(str(path)).document.export_to_markdown().strip()


def extract_docling_ocr(path: str | Path) -> str:
    """Conversion Docling avec OCR RapidOCR français."""
    return _docling_ocr().convert(str(path)).document.export_to_markdown().strip()


EXTRACTORS: dict[str, Callable[[str | Path], str]] = {
    "classic": extract_classic,
    "docling": extract_docling,
    "docling_ocr": extract_docling_ocr,
}
