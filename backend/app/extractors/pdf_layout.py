"""Reading-order reconstruction for two-column documents.

Both extraction routes return one box per visual line, sorted top to bottom.
On a CV with a sidebar, body lines and sidebar lines therefore alternate in the
output: the text is complete but unreadable for the parsers downstream.

This module finds the vertical gutter that separates the columns and emits the
main column first, the sidebar second. The geometry is already available (word
boxes, OCR boxes); nothing is re-extracted.

The guards are the ones calibrated in ``cv_pipeline/layout.py``:

- a real gutter needs a side band of at least 20 % of the page width, a column
  holding at least 8 % of the characters, and almost no line crossing the cut;
- a column made only of dates is a rail, not a sidebar: cutting it would detach
  dates from their entries;
- a sidebar does not share baselines with the body. Table cells do;
- a single, non-recursive split: the date rail of a three-column CV stays inside
  the main column.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

# Minimum share of characters on each side to call it two columns.
MIN_SIDE_SHARE = 0.08
# Minimum sidebar band width, as a fraction of the page width. Measured from
# the gutter to the page edge, not from the text extent.
MIN_SIDE_WIDTH = 0.20
# Maximum share of lines crossing the gutter (full-width headings).
MAX_CROSS_SHARE = 0.05
# Maximum share of the page height covered by crossing lines: a real gutter runs
# down the page, a table column only separates its own rows.
MAX_CROSS_VERTICAL = 0.25
# Minimum vertical overlap of the two columns.
MIN_VERTICAL_OVERLAP = 0.30
# Share of dated lines above which a column is a date rail.
MAX_RAIL_SHARE = 0.60
# Share of sidebar lines starting at the same height as a body line: above this
# it is a table rail, not a sidebar.
MAX_RAIL_ALIGN = 0.28
# Alignment tolerance, as a fraction of the median sidebar line height.
ALIGN_TOLERANCE = 0.12

# Dates and durations: "2021-Présent", "sept. 2019 - juin 2021", "05/04/2021".
_MONTHS = (
    "janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|"
    "octobre|novembre|d[ée]cembre|january|february|march|april|may|june|"
    "july|august|september|october|november|december|janv|f[ée]vr|sept|"
    "oct|nov|d[ée]c"
)
_DATE = re.compile(
    rf"\b(?:19|20)\d{{2}}\b|\b\d{{1,2}}\s*[/.-]\s*\d{{1,2}}\b|(?:{_MONTHS})"
    r"|pr[ée]sent|present|aujourd'hui|currently|now",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Line:
    """A visual line: its text and bounding box."""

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
    """Indices of lines on the left, on the right, and crossing the cut."""
    left = [i for i, line in enumerate(lines) if line.x1 <= cut]
    right = [i for i, line in enumerate(lines) if line.x0 >= cut]
    cross = [i for i, line in enumerate(lines) if _crosses(line, cut)]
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
    """True when the column is only a list of aligned dates."""
    if not indices:
        return False
    share = sum(1 for i in indices if _is_date_like(lines[i])) / len(indices)
    return share >= MAX_RAIL_SHARE


def _shares_baselines(
    side: Sequence[int], other: Sequence[int], lines: Sequence[Line]
) -> float:
    """Share of ``side`` lines starting at the same height as an ``other`` line.

    A sidebar is an autonomous column: its headings and bullets rarely line up
    with body lines. A table CV puts every left cell exactly at the height of
    its right cell.
    """
    if not side or not other:
        return 0.0
    tolerance = ALIGN_TOLERANCE * median(lines[i].y1 - lines[i].y0 for i in side)
    tops = [lines[i].y0 for i in other]
    hits = sum(
        1
        for i in side
        if any(abs(lines[i].y0 - top) <= tolerance for top in tops)
    )
    return hits / len(side)


def _is_rail(
    side: Sequence[int], other: Sequence[int], lines: Sequence[Line]
) -> bool:
    """True when the narrow column annotates the neighbouring lines."""
    return (
        _is_date_rail(side, lines)
        or _shares_baselines(side, other, lines) >= MAX_RAIL_ALIGN
    )


def find_gutter(lines: Sequence[Line], width: float) -> float | None:
    """Abscissa of the gutter between two columns, or ``None`` if linear.

    Every cut between two box edges is tried; the one maximising the text on the
    poorer side wins. This leaves two columns that actually carry text. A date
    rail loses because it holds few characters. A table CV is rejected by
    ``_is_rail``: its left cells share baselines with the right ones.
    """
    n = len(lines)
    if n < 6 or width <= 0:
        return None

    edges = sorted({edge for line in lines for edge in (line.x0, line.x1)})
    total = sum(len(line) for line in lines)
    if total == 0:
        return None

    min_side = max(3, int(MIN_SIDE_SHARE * n))
    max_cross = max(2, int(MAX_CROSS_SHARE * n))
    extent = max(line.y1 for line in lines) - min(line.y0 for line in lines)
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
            covered = _union_length(
                [(lines[i].y0, lines[i].y1) for i in cross]
            )
            if covered / extent > MAX_CROSS_VERTICAL:
                continue
        gutter = min(lines[i].x0 for i in right) - max(lines[i].x1 for i in left)
        if gutter < 0.01 * width:
            continue

        chars = (
            sum(len(lines[i]) for i in left),
            sum(len(lines[i]) for i in right),
        )
        if min(chars) < MIN_SIDE_SHARE * total:
            continue

        # The narrow side must be a real sidebar, not a rail. Band width is
        # measured from the gutter to the page edge on that side.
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
    # Re-centre the cut in the gutter so it sits between the columns instead of
    # grazing one of them.
    left, right, _ = _split(lines, best[2])
    return (max(lines[i].x1 for i in left) + min(lines[i].x0 for i in right)) / 2


def reading_order(lines: Sequence[Line], width: float) -> list[int]:
    """Indices of the lines in reading order.

    Main column first (full-width lines stay at their height), sidebar second.
    Without a gutter, the input order is returned unchanged.
    """
    cut = find_gutter(lines, width)
    if cut is None:
        return list(range(len(lines)))

    left, right, cross = _split(lines, cut)
    left_chars = sum(len(lines[i]) for i in left)
    right_chars = sum(len(lines[i]) for i in right)
    main, side = (left, right) if left_chars >= right_chars else (right, left)

    def by_position(index: int) -> tuple[float, float]:
        return (lines[index].y0, lines[index].x0)

    return sorted(main + cross, key=by_position) + sorted(side, key=by_position)


def order_texts(lines: Sequence[Line], width: float) -> list[str]:
    """Texts of the lines in reading order."""
    return [lines[i].text for i in reading_order(lines, width)]
