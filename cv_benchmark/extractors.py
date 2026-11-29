"""Extracteurs regroupés par famille."""
from functools import lru_cache

TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------- A. libs classiques (couche texte) ----------
def pdfplumber_(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)

def pymupdf_(path):
    import fitz  # pip install pymupdf
    with fitz.open(path) as doc:
        return "\n".join(page.get_text("text", sort=True) for page in doc)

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
    return "\n".join(pytesseract.image_to_string(im, lang="fra+eng") for im in _pages(path))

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
    from rapidocr_onnxruntime import RapidOCR  # pip install rapidocr-onnxruntime
    return RapidOCR()

def rapidocr_(path):
    import numpy as np
    eng = _rapidocr_engine()
    out = []
    for im in _pages(path):
        res, _ = eng(np.array(im))
        out.append("\n".join(r[1] for r in (res or [])))
    return "\n".join(out)

# ---------- C. Docling avec OCR au choix ----------
@lru_cache(maxsize=None)
def _docling(ocr: str):
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions, EasyOcrOptions, TesseractCliOcrOptions, RapidOcrOptions)
    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.ocr_options = {
        "easyocr": EasyOcrOptions(lang=["fr", "en"]),
        "tesseract": TesseractCliOcrOptions(lang=["fra", "eng"]),
        "rapidocr": RapidOcrOptions(),
    }[ocr]
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

def docling_(ocr):
    return lambda path: _docling(ocr).convert(path).document.export_to_markdown()

# ---------- Registre ----------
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
                                "best_classic": pdfplumber_, "best_ocr": tesseract_}),
}