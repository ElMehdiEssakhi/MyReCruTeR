"""Normalisation du texte avant analyse.

Le parseur reçoit du texte brut, quelle que soit sa provenance (PyMuPDF,
RapidOCR, fichier ``.txt``). Ce module ne fait aucune sémantique : il nettoie
les caractères, normalise les puces et recolle les puces isolées à la ligne
qu'elles introduisent.

Les deux routes d'extraction ne découpent pas les puces de la même façon :

- ``digital`` : ``•`` seul sur une ligne, puis le texte sur la suivante ;
- ``ocr`` : ``• texte`` sur une seule ligne.

Après :func:`lines`, les deux formes deviennent identiques.
"""
from __future__ import annotations

import re
import unicodedata

# Puces utilisées par les CV, y compris celles produites par certains OCR.
BULLETS = "•●▪◦·"

# Glyphes décoratifs des coordonnées (sidebar), retirés pour la lecture.
CONTACT_GLYPHS = "✉☎⌂✆✉"

_DASHES = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
           "\u2014": "-", "\u2212": "-"}
_QUOTES = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'}

_BULLET_ONLY = re.compile(rf"^[{re.escape(BULLETS)}]+$")
_BULLET_PREFIX = re.compile(rf"^[{re.escape(BULLETS)}]\s*")


def clean_line(line: str) -> str:
    """Normalise une ligne sans changer son contenu lisible."""
    line = unicodedata.normalize("NFKC", line or "")
    for src, dst in {**_DASHES, **_QUOTES, "\u00a0": " "}.items():
        line = line.replace(src, dst)
    # Certains OCR lisent le tiret d'intervalle « 2021 - 2024 » comme un tilde.
    line = re.sub(r"(?<=\d)\s*[~≈]\s*(?=\d)", " - ", line)
    # L'OCR confond souvent le « I » final de « Power BI » avec « l » ou « 1 ».
    line = re.sub(r"\bPower\s*B[l1|]\b", "Power BI", line)
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def is_bullet(line: str) -> bool:
    return bool(_BULLET_PREFIX.match(line))


def is_bullet_only(line: str) -> bool:
    return bool(_BULLET_ONLY.match(line.strip()))


def bullet_text(line: str) -> str:
    """Texte après la puce (la ligne elle-même si ce n'est pas une puce)."""
    return _BULLET_PREFIX.sub("", line, count=1).strip()


def strip_glyphs(line: str) -> str:
    """Retire les glyphes ``✉ ☎ ⌂`` en tête de ligne."""
    return line.lstrip().lstrip(CONTACT_GLYPHS).strip()


def lines(text: str) -> list[str]:
    """Découpe, nettoie et recolle les puces isolées.

    Une puce seule est fusionnée avec la ligne suivante (sauf si celle-ci est
    vide), ce qui rend ``digital`` et ``ocr`` comparables.
    """
    raw = [clean_line(line) for line in (text or "").splitlines()]
    raw = [line for line in raw if line]

    out: list[str] = []
    i = 0
    while i < len(raw):
        line = raw[i]
        if is_bullet_only(line) and i + 1 < len(raw):
            out.append(f"{line[0]} {raw[i + 1]}".strip())
            i += 2
        else:
            out.append(line)
            i += 1
    return out


def strip_accents(text: str) -> str:
    """Minuscules sans accents, pour comparer des valeurs."""
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def key(text: str) -> str:
    """Clé de comparaison : sans accents, sans ponctuation, espaces uniques."""
    text = strip_accents(text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return key(text).split()


def compact(text: str) -> str:
    """Clé sans espaces : tolère les mots collés par un OCR (``enInformatique``)."""
    return key(text).replace(" ", "")


def digits(text: str) -> str:
    return re.sub(r"\D", "", text or "")
