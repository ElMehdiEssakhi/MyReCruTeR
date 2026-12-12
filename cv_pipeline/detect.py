"""Analyse d'un document : qualité de la couche texte et complexité de la mise en page.

Aucune bibliothèque lourde ici : uniquement PyMuPDF, qui sert à la fois à lire la
couche texte et à mesurer la géométrie. C'est ce qui rend le routage peu coûteux
comparé à une extraction complète. Un fichier image (photo, capture) n'a pas de
couche texte : il part directement en OCR, sans ouvrir PyMuPDF.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf

# Formats image traités comme un document à part entière (CV photographié ou
# capturé, sans PDF). Le suffixe suffit : le contenu est toujours une image.
IMAGE_SUFFIXES = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
})

# ---------------------------------------------------------------------------
# Seuils
# ---------------------------------------------------------------------------
# Une page est considérée comme provenant d'un scan quand elle porte (presque)
# plus de texte mais qu'une image couvre l'essentiel de sa surface.
MIN_CHARS_PER_PAGE = 80
MIN_SCAN_IMAGE_AREA = 0.30    # surface d'image minimale pour parler de scan
IMAGE_DOMINANT_AREA = 0.50
IMAGE_DOMINANT_MAX_CHARS = 300
# Couche texte « fantôme » : du texte est présent mais invisible (rendu mode 3),
# typiquement une couche OCR ajoutée sous une image.
INVISIBLE_TEXT_SHARE = 0.60
INVISIBLE_MIN_IMAGE = 0.40
# Seuil sous lequel on considère le document comme scanné (part des pages).
SCANNED_PAGE_SHARE = 0.50

# Couche texte corrompue : on ne peut pas la réparer, il faut ré OCR-iser.
MAX_CID_SHARE = 0.02          # part des mots écrits (cid:N)
MAX_GARBAGE_SHARE = 0.02      # caractères de contrôle / de remplacement
MIN_ALPHA_SHARE = 0.50        # part de lettres hors espaces

# Complexité de mise en page : au-delà, la couche texte existe mais l'ordre de
# lecture n'est plus fiable (colonnes, tableaux). Sert au diagnostic (``kind``),
# plus au choix de route : une couche texte propre se lit complètement.
MIN_COLUMNS_COMPLEX = 2
MIN_TABLE_COMPLEX = 1
MIN_WIDE_GAP_LINES = 0.25     # lignes dont les mots sont séparés par un grand vide

_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_GUTTER_RESOLUTION = 200      # colonnes d'analyse pour la projection horizontale


@dataclass(frozen=True)
class PageFeatures:
    """Mesures d'une page, sans jugement de valeur."""

    number: int
    chars: int
    words: int
    lines: int
    alpha_share: float
    cid_share: float
    garbage_share: float
    invisible_share: float
    image_area: float
    columns: int
    tables: int
    wide_gap_lines: float
    rotation: int

    @property
    def scan_like(self) -> bool:
        """Vrai si la page semble n'être qu'une image (peu ou pas de texte).

        Une page presque vide (fin de document, saut de page) n'est pas un scan :
        il faut qu'une image occupe réellement la page pour conclure.
        """
        if self.chars < MIN_CHARS_PER_PAGE:
            return self.image_area >= MIN_SCAN_IMAGE_AREA
        if self.image_area >= IMAGE_DOMINANT_AREA and self.chars < IMAGE_DOMINANT_MAX_CHARS:
            return True
        return (
            self.invisible_share >= INVISIBLE_TEXT_SHARE
            and self.image_area >= INVISIBLE_MIN_IMAGE
        )

    @property
    def garbled(self) -> bool:
        """Vrai si du texte est présent mais inutilisable tel quel."""
        if self.chars < MIN_CHARS_PER_PAGE:
            return False          # c'est un scan, pas une couche corrompue
        if self.cid_share > MAX_CID_SHARE:
            return True
        if self.garbage_share > MAX_GARBAGE_SHARE:
            return True
        return self.alpha_share < MIN_ALPHA_SHARE

    @property
    def complex_layout(self) -> bool:
        """Vrai si l'ordre de lecture linéaire est risqué."""
        return (
            self.columns >= MIN_COLUMNS_COMPLEX
            or self.tables >= MIN_TABLE_COMPLEX
            or self.wide_gap_lines >= MIN_WIDE_GAP_LINES
        )


@dataclass(frozen=True)
class Analysis:
    """Verdict de routage pour un PDF entier."""

    path: Path
    pages: tuple[PageFeatures, ...]
    kind: Literal["scanned", "garbled", "digital_simple", "digital_complex"]
    route: Literal["digital", "ocr"]
    reason: str
    evidence: dict = field(default_factory=dict)

    @property
    def chars_per_page(self) -> float:
        return sum(p.chars for p in self.pages) / max(1, len(self.pages))


# ---------------------------------------------------------------------------
# Mesures géométriques
# ---------------------------------------------------------------------------
def _column_bands(words: list[tuple[float, float, float, float]], width: float,
                  min_gap: float = 0.02, min_band_share: float = 0.08) -> int:
    """Compte les bandes verticales séparées par des « gouttières » vides.

    On projette les boîtes de mots sur l'axe horizontal : un intervalle sans aucun
    mot est une gouttière. Deux bandes suffisent à signaler deux colonnes.
    """
    if not words or width <= 0:
        return 1
    n = _GUTTER_RESOLUTION
    cover = [0] * n
    for x0, _, x1, _ in words:
        a = max(0, min(n - 1, int(x0 / width * n)))
        b = max(0, min(n - 1, int(x1 / width * n)))
        for i in range(a, b + 1):
            cover[i] += 1

    gaps: list[tuple[int, int]] = []
    run = 0
    for i, c in enumerate(cover):
        if c == 0:
            run += 1
            continue
        if run >= min_gap * n:
            gaps.append((i - run, i))
        run = 0
    if run >= min_gap * n:
        gaps.append((n - run, n))
    # Les marges ne sont pas des colonnes.
    gaps = [g for g in gaps if g[0] > 0 and g[1] < n]
    if not gaps:
        return 1

    bands, prev, total = [], 0, len(words)
    for a, b in gaps:
        bands.append((prev, a))
        prev = b
    bands.append((prev, n))
    kept = [bd for bd in bands if _words_in_band(words, width, bd, n) >= min_band_share * total]
    return max(1, len(kept))


def _words_in_band(words, width, band, n) -> int:
    lo, hi = band[0] / n * width, band[1] / n * width
    return sum(1 for x0, _, x1, _ in words if x1 >= lo and x0 <= hi)


def _wide_gap_share(words: list[tuple], width: float) -> float:
    """Part des lignes contenant un vide horizontal anormal entre deux mots.

    Complète la détection de colonnes : attrape les mises en page où la gouttière
    est interrompue (tableau sans bordure, ligne « libellé ... valeur »).
    """
    by_line: dict[tuple[int, int], list[tuple]] = {}
    for x0, _, x1, _, word, block, line, *_ in words:
        by_line.setdefault((block, line), []).append((x0, x1, word))
    if not by_line:
        return 0.0

    suspicious = 0
    for items in by_line.values():
        items.sort()
        if len(items) < 2:
            continue
        span = items[-1][1] - items[0][0]
        gap = max(b[0] - a[1] for a, b in zip(items, items[1:]))
        if span > 0.35 * width and gap > 0.10 * width:
            suspicious += 1
    return suspicious / len(by_line)


def _char_shares(text: str, words: int) -> tuple[float, float, float]:
    stripped = [c for c in text if not c.isspace()]
    if not stripped:
        return 0.0, 0.0, 0.0
    letters = sum(1 for c in stripped if _LETTER.match(c))
    garbage = sum(
        1 for c in stripped
        if unicodedata.category(c) in {"Cc", "Cf", "Co", "Cs"} or c == "\ufffd"
    )
    cid = text.count("(cid:") / max(1, words)
    return letters / len(stripped), cid, garbage / len(stripped)


def _invisible_share(page: pymupdf.Page, chars: int) -> float:
    """Part du texte tracé en mode invisible (rendu 3)."""
    if chars <= 0:
        return 0.0
    try:
        trace = page.get_texttrace()
    except Exception:            # noqa: BLE001 - certaines pages exotiques
        return 0.0
    hidden = 0
    for span in trace:
        if span.get("type") != 3:
            continue
        for ch in span.get("chars", ()):
            try:
                hidden += len(ch[0])
            except (TypeError, IndexError):
                hidden += 1
    return min(1.0, hidden / chars)


def page_features(page: pymupdf.Page) -> PageFeatures:
    """Calcule les mesures d'une page. Ne lève pas sur une page illisible."""
    width = page.rect.width or 1.0
    area = abs(page.rect) or 1.0
    text = page.get_text("text")
    chars = len(text.strip())
    words = list(page.get_text("words"))
    alpha, cid, garbage = _char_shares(text, len(words))

    image_area = 0.0
    for img in page.get_images(full=True):
        for rect in page.get_image_rects(img[0]):
            image_area += abs(rect) / area
    image_area = min(1.0, image_area)

    boxes = [(w[0], w[1], w[2], w[3]) for w in words]
    try:
        tables = len(page.find_tables().tables)
    except Exception:            # noqa: BLE001 - pas de détecteur disponible
        tables = 0

    return PageFeatures(
        number=page.number + 1,
        chars=chars,
        words=len(words),
        lines=len({(w[5], w[6]) for w in words}),
        alpha_share=alpha,
        cid_share=cid,
        garbage_share=garbage,
        invisible_share=_invisible_share(page, chars),
        image_area=image_area,
        columns=_column_bands(boxes, width),
        tables=tables,
        wide_gap_lines=_wide_gap_share(words, width),
        rotation=page.rotation,
    )


# ---------------------------------------------------------------------------
# Décision
# ---------------------------------------------------------------------------
def decide(path: Path, pages: tuple[PageFeatures, ...]) -> Analysis:
    """Choisit la route d'extraction à partir des mesures des pages.

    Deux routes seulement : ``ocr`` quand aucune couche texte n'est exploitable
    (scan, couche invisible ou corrompue), ``digital`` sinon. La complexité de
    mise en page ne change plus la route — une couche texte propre reste
    complète même en deux colonnes — mais elle est reportée dans ``kind`` et
    dans la raison, pour signaler un ordre de lecture probablement imparfait.
    """
    if not pages:
        return Analysis(path, pages, "scanned", "ocr", "pdf sans page", {})

    scanned = sum(1 for p in pages if p.scan_like) / len(pages)
    garbled = sum(1 for p in pages if p.garbled) / len(pages)
    complex_pages = [p for p in pages if p.complex_layout and not p.scan_like]

    evidence = {
        "scanned_page_share": round(scanned, 3),
        "garbled_page_share": round(garbled, 3),
        "chars_per_page": round(sum(p.chars for p in pages) / len(pages), 1),
        "max_image_area": round(max(p.image_area for p in pages), 3),
        "max_invisible_share": round(max(p.invisible_share for p in pages), 3),
        "max_cid_share": round(max(p.cid_share for p in pages), 3),
        "min_alpha_share": round(min(p.alpha_share for p in pages), 3),
        "max_columns": max(p.columns for p in pages),
        "tables": sum(p.tables for p in pages),
        "max_wide_gap_lines": round(max(p.wide_gap_lines for p in pages), 3),
        "rotated_pages": sum(1 for p in pages if p.rotation),
    }

    if scanned >= SCANNED_PAGE_SHARE:
        page = max(pages, key=lambda p: (p.image_area, -p.chars))
        if page.image_area >= IMAGE_DOMINANT_AREA and page.chars < IMAGE_DOMINANT_MAX_CHARS:
            reason = "image sans couche texte exploitable"
        elif page.invisible_share >= INVISIBLE_TEXT_SHARE:
            reason = "couche texte invisible sous une image"
        else:
            reason = "trop peu de texte par page"
        return Analysis(path, pages, "scanned", "ocr", reason, evidence)

    if garbled >= 0.5:
        page = max(pages, key=lambda p: p.cid_share)
        if page.cid_share > MAX_CID_SHARE:
            reason = "couche texte composée de glyphes (cid:)"
        elif page.garbage_share > MAX_GARBAGE_SHARE:
            reason = "caractères de remplacement / de contrôle"
        else:
            reason = "trop peu de lettres pour du texte réel"
        return Analysis(path, pages, "garbled", "ocr", reason, evidence)

    if complex_pages:
        page = complex_pages[0]
        if page.tables:
            reason = f"tableau détecté ({sum(p.tables for p in pages)} au total)"
        elif page.columns >= MIN_COLUMNS_COMPLEX:
            reason = f"{page.columns} colonnes de texte"
        else:
            reason = "lignes à grand vide horizontal (lecture non linéaire)"
        return Analysis(path, pages, "digital_complex", "digital", reason, evidence)

    return Analysis(path, pages, "digital_simple", "digital",
                    "couche texte propre, mise en page linéaire", evidence)


def is_image(path: str | Path) -> bool:
    """Vrai si le chemin désigne un format image accepté par le pipeline."""
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def image_analysis(path: str | Path) -> Analysis:
    """Verdict de routage pour une image seule : OCR obligatoire.

    Une image n'a ni pages PDF ni couche texte cachée, donc toutes les mesures
    qui décident d'un PDF sont connues d'avance. On fabrique une page unique
    pour garder le même contrat ``Analysis`` et les mêmes consommateurs
    (``Result``, CLI, CSV) que pour un PDF.
    """
    path = Path(path)
    page = PageFeatures(
        number=1, chars=0, words=0, lines=0, alpha_share=0.0,
        cid_share=0.0, garbage_share=0.0, invisible_share=0.0,
        image_area=1.0, columns=1, tables=0, wide_gap_lines=0.0, rotation=0,
    )
    return Analysis(
        path, (page,), "scanned", "ocr",
        "image sans couche texte (OCR requis)",
        {"source": "image", "suffix": path.suffix.lower()},
    )


def analyze(path: str | Path) -> Analysis:
    """Ouvre le document et renvoie le verdict de routage complet.

    Un PDF est mesuré page par page avec PyMuPDF ; une image est routée vers
    l'OCR sans être ouverte (elle n'a, par définition, aucune couche texte).
    """
    path = Path(path)
    if is_image(path):
        return image_analysis(path)
    with pymupdf.open(path) as doc:
        pages = tuple(page_features(page) for page in doc)
    return decide(path, pages)
