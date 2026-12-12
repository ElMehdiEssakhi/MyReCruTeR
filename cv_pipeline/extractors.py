"""Les deux routes d'extraction du routeur.

- ``digital`` : PyMuPDF, couche texte seule. Le PDF a un texte exploitable :
  c'est la route la moins chère et la plus complète — 1.000 de ``field_recall``
  sur les trois mises en page du benchmark, à égalité avec pdfplumber mais 25
  fois plus rapide (``cv_benchmark/results/decision_table.md``).
- ``ocr`` : RapidOCR (PP-OCRv6 ``fr``) sur les pages rendues en images. Seule
  route qui lit un scan : 0.99 de ``field_recall`` sur les scans légers comme
  forts, ~6 s par PDF. Lit aussi directement un fichier image (`.jpg`, `.png`,
  `.webp`, `.tif`), y compris les images multi-frames.

Docling n'est plus une route. Sans OCR il n'ajoute aucun champ à un PDF
numérique pour plus de 500 fois le temps de PyMuPDF ; avec OCR il perd le sidebar
des scans dégradés (colonne latérale prise pour une figure). Mesures et
contre-épreuves : README de ``cv_benchmark``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

from .detect import is_image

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

    Les mots sont regroupés par ``(bloc, ligne)`` pour retrouver les lignes
    visuelles et leur boîte, puis remis dans l'ordre de lecture : un PDF
    numérique à bandeau latéral a le même défaut d'entrelacement qu'un scan.
    """
    import pymupdf

    from .layout import Line, order_texts

    lines: list[str] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            grouped: dict[tuple[int, int], tuple[list, list[str]]] = {}
            for w in page.get_text("words", sort=True):
                key = (w[5], w[6])
                if key not in grouped:
                    grouped[key] = ([w[0], w[1], w[2], w[3]], [w[4]])
                    continue
                box, words = grouped[key]
                box[0], box[1] = min(box[0], w[0]), min(box[1], w[1])
                box[2], box[3] = max(box[2], w[2]), max(box[3], w[3])
                words.append(w[4])
            page_lines = [Line(*box, " ".join(words)) for box, words in grouped.values()]
            lines.extend(order_texts(page_lines, page.rect.width))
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


def _ocr_images(images) -> list[str]:
    """Passe une séquence d'images (PIL) au moteur et concatène les lignes.

    RapidOCR classe les lignes de haut en bas, ce qui entrelace les colonnes
    d'une CV à deux colonnes. ``layout.reading_order`` les regroupe par colonne
    à partir des boîtes déjà calculées : aucun OCR supplémentaire.
    """
    import numpy as np

    from .layout import Line, order_texts

    engine = _rapidocr()
    lines: list[str] = []
    for image in images:
        result = engine(np.array(image))
        if result.boxes is None:
            lines.extend(result.txts or ())
            continue
        boxes = []
        for box, text in zip(result.boxes, result.txts or ()):
            xs = [point[0] for point in box]
            ys = [point[1] for point in box]
            boxes.append(Line(min(xs), min(ys), max(xs), max(ys), text))
        lines.extend(order_texts(boxes, image.size[0]))
    return lines


def extract_ocr(path: str | Path) -> str:
    """OCR d'un PDF page par page, ou d'un fichier image.

    Un PDF est rendu à ``OCR_DPI`` avec pdf2image. Une image est lue telle
    quelle avec Pillow : l'orientation EXIF est appliquée (photo de téléphone)
    et les formats multi-frames (`.tif`) sont parcourus dans l'ordre.
    """
    path = Path(path)
    if is_image(path):
        from PIL import Image, ImageOps, ImageSequence

        with Image.open(path) as opened:
            frames = [ImageOps.exif_transpose(frame).convert("RGB").copy()
                      for frame in ImageSequence.Iterator(opened)]
        return "\n".join(_ocr_images(frames)).strip()

    from pdf2image import convert_from_path

    return "\n".join(_ocr_images(convert_from_path(str(path), dpi=OCR_DPI))).strip()


EXTRACTORS: dict[str, Callable[[str | Path], str]] = {
    "digital": extract_digital,
    "ocr": extract_ocr,
}
