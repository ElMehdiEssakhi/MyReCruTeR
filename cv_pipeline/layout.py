"""Reconstruction de l'ordre de lecture pour les documents à deux colonnes.

RapidOCR renvoie une boîte par ligne visuelle, triée de haut en bas. Sur une CV à
deux colonnes, deux lignes de même hauteur — l'une dans le corps, l'autre dans le
bandeau latéral — sont donc voisines dans la sortie : le texte alterne d'une
colonne à l'autre et devient inutilisable en aval.

Ce module retrouve la gouttière verticale qui sépare les colonnes, puis émet la
colonne principale d'abord et le bandeau latéral ensuite. La géométrie est déjà
là (``result.boxes``) ; il n'y a rien à ré-OCRer.

Quatre garde-fous, appris sur les CV réelles :

- la coupure doit être une vraie gouttière : une bande latérale d'au moins 20 %
  de la largeur (mesurée de la gouttière au bord, pas l'étendue du texte),
  colonne d'au moins 8 % des caractères, et presque aucune ligne qui l'enjambe.
  Une CV mise en tableau a, elle, des lignes de prose qui passent d'une colonne à
  l'autre : la réordonner séparerait les libellés de leur contenu ;
- une colonne faite de dates n'est pas un bandeau mais un rail : la couper
  détacherait les dates de leurs entrées ;
- un bandeau ne partage pas ses lignes de base avec le corps. Un rail de tableau,
  si : chaque cellule de gauche commence exactement à la hauteur de sa cellule de
  droite, parce que les deux forment une ligne du tableau ;
- un seul découpage, non récursif : le rail de dates d'une CV à trois colonnes tombe
  *à l'intérieur* de la colonne principale et doit y rester.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median
from typing import Sequence

# Part minimale de chaque côté (en caractères) pour parler de deux colonnes.
MIN_SIDE_SHARE = 0.08
# Largeur minimale du bandeau latéral, en fraction de la largeur de page. On
# mesure la bande réservée au bandeau — de la gouttière au bord de la page — et
# non l'étendue du texte : sur un bandeau réel, le texte s'arrête bien avant le
# bord (16 % de la page sur ``cv_benchmark/data/pdf``, pour une bande de 28 %),
# alors que la bande, elle, reste large.
MIN_SIDE_WIDTH = 0.20
# Part maximale de lignes qui traversent la gouttière (en-têtes pleine largeur).
MAX_CROSS_SHARE = 0.05
# Part maximale de la hauteur couverte par ces lignes : une gouttière réelle
# court sur toute la page, une colonne de tableau ne sépare que ses propres lignes.
MAX_CROSS_VERTICAL = 0.25
# Chevauchement vertical minimal des deux colonnes.
MIN_VERTICAL_OVERLAP = 0.30
# Part de lignes datées au-delà de laquelle une colonne est un rail de dates.
MAX_RAIL_SHARE = 0.60
# Part des lignes du bandeau qui commencent à la même hauteur qu'une ligne du
# corps : au-delà, ce n'est pas un bandeau mais un rail de tableau. Sur les 90
# PDF natifs de ``cv_benchmark``, un bandeau plafonne à 0.25 et une CV en tableau
# démarre à 0.31 — chaque cellule de gauche s'aligne sur sa cellule de droite.
MAX_RAIL_ALIGN = 0.28
# Tolérance d'alignement, en fraction de la hauteur de ligne médiane du bandeau :
# la même mesure passe d'un PDF en points à un scan en pixels.
ALIGN_TOLERANCE = 0.12

# Dates et durées : « 2021-Présent », « sept. 2019 - juin 2021 », « 05/04/2021 ».
_MONTHS = ("janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|"
           "octobre|novembre|d[ée]cembre|january|february|march|april|may|june|"
           "july|august|september|october|november|december|janv|f[ée]vr|sept|"
           "oct|nov|d[ée]c")
_DATE = re.compile(
    rf"\b(?:19|20)\d{{2}}\b|\b\d{{1,2}}\s*[/.-]\s*\d{{1,2}}\b|(?:{_MONTHS})"
    r"|pr[ée]sent|present|aujourd'hui|currently|now",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Line:
    """Une ligne visuelle : son texte et sa boîte englobante."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    def __len__(self) -> int:
        return len(self.text)


def _crosses(line: Line, cut: float) -> bool:
    return line.x0 < cut < line.x1


def _split(lines: Sequence[Line], cut: float) -> tuple[list[int], list[int], list[int]]:
    """Indices des lignes à gauche, à droite et à cheval sur la coupure."""
    left = [i for i, ln in enumerate(lines) if ln.x1 <= cut]
    right = [i for i, ln in enumerate(lines) if ln.x0 >= cut]
    cross = [i for i, ln in enumerate(lines) if _crosses(ln, cut)]
    return left, right, cross


def _span(indices: Sequence[int], lines: Sequence[Line]) -> tuple[float, float]:
    return (min(lines[i].y0 for i in indices), max(lines[i].y1 for i in indices))


def _union_length(intervals: Sequence[tuple[float, float]]) -> float:
    total, current = 0.0, None
    for y0, y1 in sorted(intervals):
        if current is None or y0 > current[1]:
            if current is not None:
                total += current[1] - current[0]
            current = [y0, y1]
        else:
            current[1] = max(current[1], y1)
    if current is not None:
        total += current[1] - current[0]
    return total


def _is_date_like(line: Line) -> bool:
    return len(line.text.split()) <= 6 and bool(_DATE.search(line.text))


def _is_date_rail(indices: Sequence[int], lines: Sequence[Line]) -> bool:
    """Vrai si la colonne n'est qu'une liste de dates alignées.

    Les couper les détacherait de leurs entrées : il faut alors garder l'ordre
    d'origine, qui fait déjà suivre chaque date de sa ligne.
    """
    if not indices:
        return False
    share = sum(1 for i in indices if _is_date_like(lines[i])) / len(indices)
    return share >= MAX_RAIL_SHARE


def _shares_baselines(side: Sequence[int], other: Sequence[int],
                      lines: Sequence[Line]) -> float:
    """Part des lignes de ``side`` qui commencent à la même hauteur qu'une ligne de ``other``.

    Un bandeau latéral est une colonne autonome : ses titres et ses puces tombent
    rarement en face des lignes du corps. Une CV mise en tableau, elle, place
    chaque cellule de gauche exactement à la hauteur de sa cellule de droite.
    """
    if not side or not other:
        return 0.0
    tolerance = ALIGN_TOLERANCE * median(lines[i].y1 - lines[i].y0 for i in side)
    tops = [lines[i].y0 for i in other]
    hits = sum(1 for i in side
               if any(abs(lines[i].y0 - top) <= tolerance for top in tops))
    return hits / len(side)


def _is_rail(side: Sequence[int], other: Sequence[int],
             lines: Sequence[Line]) -> bool:
    """Vrai si la colonne étroite annote les lignes d'à côté au lieu de vivre sa vie."""
    return (_is_date_rail(side, lines)
            or _shares_baselines(side, other, lines) >= MAX_RAIL_ALIGN)


def find_gutter(lines: Sequence[Line], width: float) -> float | None:
    """Abscisse de la gouttière entre deux colonnes, ou ``None`` si la page est linéaire.

    On essaie toutes les coupures situées entre deux bords de boîte et on garde
    celle qui maximise le texte du côté le plus pauvre : c'est la seule qui
    laisse deux colonnes réellement porteuses. Le rail de dates d'une CV à trois
    colonnes perd cet arbitrage, parce qu'il ne pèse presque rien en caractères.
    Une CV mise en tableau est écartée autrement : ses cellules de gauche
    partagent leurs lignes de base avec celles de droite (voir ``_is_rail``).
    """
    n = len(lines)
    if n < 6 or width <= 0:
        return None

    edges = sorted({e for ln in lines for e in (ln.x0, ln.x1)})
    total = sum(len(ln) for ln in lines)
    if total == 0:
        return None

    min_side = max(3, int(MIN_SIDE_SHARE * n))
    max_cross = max(2, int(MAX_CROSS_SHARE * n))
    extent = max(ln.y1 for ln in lines) - min(ln.y0 for ln in lines)
    best: tuple[int, int, float] | None = None

    for a, b in zip(edges, edges[1:]):
        if b - a < 0.003 * width:
            continue
        cut = (a + b) / 2
        if not (0.05 * width <= cut <= 0.95 * width):
            continue
        left, right, cross = _split(lines, cut)
        if len(left) < min_side or len(right) < min_side:
            continue
        if len(cross) > max_cross:
            continue
        if extent > 0:
            covered = _union_length([(lines[i].y0, lines[i].y1) for i in cross])
            if covered / extent > MAX_CROSS_VERTICAL:
                continue
        gutter = min(lines[i].x0 for i in right) - max(lines[i].x1 for i in left)
        if gutter < 0.01 * width:
            continue

        chars = (sum(len(lines[i]) for i in left), sum(len(lines[i]) for i in right))
        if min(chars) < MIN_SIDE_SHARE * total:
            continue

        # Le côté le plus étroit doit être un vrai bandeau, pas un rail.
        # Largeur de bande = de la gouttière au bord de la page de ce côté.
        left_band = cut
        right_band = width - cut
        if left_band <= right_band:
            side, other, side_width = left, right, left_band
        else:
            side, other, side_width = right, left, right_band
        if side_width < MIN_SIDE_WIDTH * width:
            continue
        if _is_rail(side, other, lines):
            continue

        (ly0, ly1), (ry0, ry1) = _span(left, lines), _span(right, lines)
        overlap = max(0.0, min(ly1, ry1) - max(ly0, ry0))
        span_extent = max(ly1, ry1) - min(ly0, ry0)
        if span_extent <= 0 or overlap / span_extent < MIN_VERTICAL_OVERLAP:
            continue

        score = (min(chars), int(gutter))
        if best is None or score > best[:2]:
            best = (*score, cut)

    if best is None:
        return None
    # Recentrer la coupure dans la gouttière : elle tombe alors entre les deux
    # colonnes au lieu de raser le bord de l'une d'elles.
    left, right, _ = _split(lines, best[2])
    return (max(lines[i].x1 for i in left) + min(lines[i].x0 for i in right)) / 2


def reading_order(lines: Sequence[Line], width: float) -> list[int]:
    """Indices des lignes dans l'ordre de lecture.

    Colonne principale d'abord (les lignes pleine largeur y restent à leur
    hauteur), bandeau latéral ensuite. Sans gouttière, l'ordre d'entrée est
    rendu tel quel : le comportement des documents linéaires ne change pas.
    """
    cut = find_gutter(lines, width)
    if cut is None:
        return list(range(len(lines)))

    left, right, cross = _split(lines, cut)
    left_chars = sum(len(lines[i]) for i in left)
    right_chars = sum(len(lines[i]) for i in right)
    main, side = (left, right) if left_chars >= right_chars else (right, left)

    by_position = lambda i: (lines[i].y0, lines[i].x0)  # noqa: E731
    return (sorted(main + cross, key=by_position)
            + sorted(side, key=by_position))


def order_texts(lines: Sequence[Line], width: float) -> list[str]:
    """Textes des lignes dans l'ordre de lecture."""
    return [lines[i].text for i in reading_order(lines, width)]
