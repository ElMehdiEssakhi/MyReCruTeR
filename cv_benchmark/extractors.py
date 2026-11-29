"""Extracteurs regroupés par famille."""
from functools import lru_cache

from common import ROOT

TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Pack de langues local (pas besoin des droits admin sur Program Files).
# Contient au minimum fra.traineddata et eng.traineddata.
TESSDATA_DIR = ROOT / "tessdata"


def _tessdata_dir() -> str | None:
    """Dossier tessdata local s'il contient le pack français, sinon None."""
    return str(TESSDATA_DIR) if (TESSDATA_DIR / "fra.traineddata").exists() else None

# ---------- A. libs classiques (couche texte) ----------
def pdfplumber_(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)

def pymupdf_(path):
    """Texte par ligne, reconstruit à partir des mots.

    ``page.get_text("text", sort=True)`` recolle parfois deux blocs voisins sans
    espace (« LinkedIn RecruiterAnglais ») : le champ est présent mais collé, et
    la recherche par mot entier le rate. Repasser par les mots garde une espace
    entre eux et donne le même texte que pdfplumber, 50 fois plus vite.
    """
    import pymupdf
    lines = []
    with pymupdf.open(path) as doc:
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
    return "\n".join(lines)

def pypdf_(path):
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)

def pdfminer_(path):
    from pdfminer.high_level import extract_text  # pip install pdfminer.six
    return extract_text(path)

# ---------- B. OCR (images) ----------
def _pages(path, dpi=200):
    from pdf2image import convert_from_path
    return convert_from_path(path, dpi=dpi)

def tesseract_(path):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
    tessdata = _tessdata_dir()
    # Sous Windows, pytesseract conserve les guillemets (shlex posix=False) :
    # on passe donc le chemin sans quotes (le dépôt ne contient pas d'espace).
    config = f"--tessdata-dir {tessdata}" if tessdata else ""
    return "\n".join(pytesseract.image_to_string(im, lang="fra+eng", config=config) for im in _pages(path))

@lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr  # pip install easyocr
    return easyocr.Reader(["fr", "en"], gpu=False)

def easyocr_(path):
    import numpy as np
    r = _easyocr_reader()
    return "\n".join("\n".join(r.readtext(np.array(im), detail=0, paragraph=True)) for im in _pages(path))

@lru_cache(maxsize=1)
def _rapidocr_engine():
    # rapidocr >= 3 : modèles PP-OCRv6 multilingues (fr) via ONNX Runtime.
    from rapidocr import RapidOCR
    return RapidOCR(params={
        "Det.lang_type": "fr",
        "Rec.lang_type": "fr",
        "Global.log_level": "warning",
    })

def rapidocr_(path):
    import numpy as np
    eng = _rapidocr_engine()
    out = []
    for im in _pages(path):
        res = eng(np.array(im))
        out.append("\n".join(res.txts or ()))
    return "\n".join(out)

# ---------- C. Docling avec OCR au choix ----------
@lru_cache(maxsize=None)
def _docling(ocr: str | None):
    """Convertisseur Docling mémoïsé. ``ocr=None`` -> OCR désactivé."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions, EasyOcrOptions, TesseractCliOcrOptions, RapidOcrOptions)
    opts = PdfPipelineOptions()
    opts.do_ocr = ocr is not None
    opts.do_table_structure = True
    if ocr is not None:
        opts.ocr_options = {
            "easyocr": EasyOcrOptions(lang=["fr", "en"]),
            "tesseract": TesseractCliOcrOptions(lang=["fra", "eng"],
                                                tesseract_cmd=TESSERACT_EXE,
                                                path=_tessdata_dir()),
            # lang="fr" -> PP-OCRv6 français (le défaut de Docling est "ch").
            "rapidocr": RapidOcrOptions(lang=["fr"]),
        }[ocr]
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

def docling_(ocr):
    return lambda path: _docling(ocr).convert(path).document.export_to_markdown()

def docling_no_ocr_(path):
    """Docling orienté structure sur la couche texte, sans OCR.

    Utile pour un PDF numérique à mise en page complexe : l'ordre de lecture et les
    tableaux sont reconstruits, sans le coût ni la dégradation de l'OCR.
    """
    return _docling(None).convert(path).document.export_to_markdown()

# ---------- Registre ----------
# Deux découpages coexistent :
#  - par moteur (classic / ocr / layout) : matière première historique ;
#  - par condition d'entrée (digital / scan) : sert la table de décision (06).
# Les familles se recouvrent volontairement : le cache d'extraction est partagé
# entre elles par 04_evaluate.py --use-cache (pymupdf -> classic et digital, etc.).
FAMILIES = {
    "classic": dict(kinds=["native"],
                    extractors={"pdfplumber": pdfplumber_, "pymupdf": pymupdf_,
                                "pypdf": pypdf_, "pdfminer": pdfminer_}),
    "ocr":     dict(kinds=["scan_light", "scan_heavy"],
                    extractors={"tesseract": tesseract_, "easyocr": easyocr_, "rapidocr": rapidocr_}),
    "layout":  dict(kinds=None,   # tous les types de PDF
                    extractors={"docling_easyocr": docling_("easyocr"),
                                "docling_tesseract": docling_("tesseract"),
                                "docling_rapidocr": docling_("rapidocr"),
                                # à ajouter après les benchmarks A et B : les gagnants
                                "best_classic": pdfplumber_, "best_ocr": rapidocr_}),
    # --- par condition d'entrée ---
    "digital": dict(kinds=["native"],
                    extractors={"pymupdf": pymupdf_,
                                "pdfplumber": pdfplumber_,
                                "docling_no_ocr": docling_no_ocr_}),
    "scan":    dict(kinds=["scan_light", "scan_heavy"],
                    extractors={"tesseract": tesseract_,
                                "rapidocr": rapidocr_,
                                "easyocr": easyocr_,
                                "docling_rapidocr": docling_("rapidocr")}),
}