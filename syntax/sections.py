"""Découpage en sections à partir des titres détectés."""
from __future__ import annotations

from dataclasses import dataclass

from .headings import Heading

Pair = tuple[int, str]


def ranges(lines: list[str], headings: list[Heading]) -> dict[str, list[list[Pair]]]:
    """Contenu de chaque section, découpé par titre.

    Une section va du titre suivant (exclu) au titre suivant, tous types
    confondus. Dans un document à deux colonnes fusionnées ces bornes sont
    approximatives : les extracteurs de champs utilisent alors la forme des
    lignes plutôt que la position.
    """
    ordered = sorted(headings, key=lambda h: h.index)
    out: dict[str, list[list[Pair]]] = {}
    for n, heading in enumerate(ordered):
        end = ordered[n + 1].index if n + 1 < len(ordered) else len(lines)
        block = [(i, lines[i]) for i in range(heading.index + 1, end)]
        out.setdefault(heading.section, []).append(block)
    return out


def flatten(blocks: list[list[Pair]]) -> list[Pair]:
    return [pair for block in blocks for pair in block]
