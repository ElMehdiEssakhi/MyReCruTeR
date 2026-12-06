"""Listes : compétences, langues, certifications.

Les compétences n'ont pas de forme unique selon la mise en page :

- ``one_column`` : une ligne ``SQL, Python, ...`` ;
- ``table``      : une cellule par ligne ;
- ``sidebar``    : ``• Python`` intercalé entre les expériences.

D'où deux stratégies complémentaires : le contenu de la section quand l'ordre
des titres est fiable, et la forme ``puce + mot court`` quand les colonnes sont
fusionnées.
"""
from __future__ import annotations

import re

from . import contact, headings, sections
from .headings import Heading
from .preprocess import bullet_text, is_bullet, key, words

_LEVEL = r"([ABC])\s?([12lI])"
_PAREN_LANG = re.compile(
    r"([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’ .\-]{1,30}?)\s*\(" + _LEVEL + r"\)"
)
_DASH_LANG = re.compile(
    r"^([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’ .\-]{1,30}?)\s*-\s*" + _LEVEL + r"$"
)
_LEVEL_ONLY = re.compile(r"^([ABC])\s?([12lI])$", re.IGNORECASE)
_YEAR_RANGE = re.compile(r"^(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}$")


def _level(letter: str, digit: str) -> str:
    """Niveau canonique : l'OCR confond « 1 » avec « l » ou « I »."""
    return f"{letter.upper()}{1 if digit in '1lI' else digit}"

# Mots qui ne peuvent pas terminer une compétence : la vraie valeur est coupée
# ou absente.
_DANGLING = {
    "de", "du", "des", "la", "le", "les", "et", "ou", "a", "au", "aux",
    "en", "pour", "avec", "dans", "sur", "par", "and", "of", "the", "with",
    "for", "in", "to", "on", "at",
}


def _clean_candidate(value: str) -> str:
    value = bullet_text(value).strip(" .,;:-")
    return re.sub(r"\s+", " ", value)


def _plausible_skill(value: str) -> bool:
    if not value or "@" in value or "|" in value:
        return False
    if _LEVEL_ONLY.match(value) or _YEAR_RANGE.match(value):
        return False
    if _DASH_LANG.match(value) or _PAREN_LANG.search(value):
        return False
    tokens = words(value)
    if not 1 <= len(tokens) <= 5 or len(value) > 45:
        return False
    # « Gestion de la paie » est une compétence ; « Mise en place de » est un
    # fragment de phrase recollé par erreur.
    return tokens[-1] not in _DANGLING


def languages(lines: list[str], hs: list[Heading]) -> list[dict]:
    """Trois écritures : ``Nom (C1)``, ``Nom - C1``, ``Nom`` puis ``C1``.

    La dernière forme est celle des tableaux. Le rendu numérique lit les
    cellules ligne par ligne (``Français`` / ``C1``), certains OCR les lisent
    colonne par colonne (tous les noms, puis tous les niveaux). Les deux
    lectures sont donc traitées : appariement par paires si les niveaux suivent
    les noms, sinon appariement rang par rang.
    """
    found: list[dict] = []
    seen: set[str] = set()

    def add(name: str, level: str) -> None:
        name = name.strip(" .,;:-")
        if not name or len(words(name)) > 3 or _LEVEL_ONLY.match(name):
            return
        if key(name) in seen:
            return
        seen.add(key(name))
        found.append(dict(name=name, level=level))

    text = "\n".join(lines)
    for name, letter, digit in _PAREN_LANG.findall(text):
        add(name, _level(letter, digit))

    for line in lines:
        match = _DASH_LANG.match(line.strip())
        if match:
            add(match.group(1), _level(match.group(2), match.group(3)))

    blocks = sections.flatten(sections.ranges(lines, hs).get("languages", []))
    levels = [(pos, _LEVEL_ONLY.match(line.strip()))
              for pos, (_, line) in enumerate(blocks)
              if _LEVEL_ONLY.match(line.strip())]
    names = [(pos, line) for pos, (_, line) in enumerate(blocks)
             if not _LEVEL_ONLY.match(line.strip())
             and 1 <= len(words(line)) <= 3 and not is_bullet(line)]
    if levels and len(levels) == len(names):
        for (_, name), (_, level) in zip(names, levels):
            add(name, _level(*level.groups()))
    else:
        for pos, match in levels:
            if pos == 0:
                continue
            name = blocks[pos - 1][1].strip()
            if (1 <= len(words(name)) <= 3 and not is_bullet(name)
                    and not _LEVEL_ONLY.match(name)):
                add(name, _level(*match.groups()))
    return found


def skills(lines: list[str], hs: list[Heading], *, interleaved: bool,
           excluded: set[int]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = _clean_candidate(value)
        if not _plausible_skill(value):
            return
        k = key(value)
        if k and k not in seen:
            seen.add(k)
            out.append(value)

    if interleaved:
        # Colonne latérale : « • Python » est une compétence, « • Rédaction... »
        # une puce d'expérience. La longueur tranche.
        for i, line in enumerate(lines):
            if i in excluded or not is_bullet(line):
                continue
            if len(words(line)) <= 5:
                add(bullet_text(line))
        return out

    blocks = [(i, line) for i, line in sections.flatten(
        sections.ranges(lines, hs).get("skills", [])) if i not in excluded]
    if not blocks:
        # Pas de titre « Compétences » : repli sur la forme des puces.
        for i, line in enumerate(lines):
            if i not in excluded and is_bullet(line) and len(words(line)) <= 5:
                add(bullet_text(line))
        return out

    # Une liste écrite en paragraphe peut être coupée par le rendu :
    # « ..., Gestion » puis « de la paie, Excel ». Si la section contient des
    # virgules, c'est un paragraphe : on recolle avant de découper. Une grille
    # (une compétence par ligne) n'a pas de virgule et garde ses lignes.
    if any("," in line for _, line in blocks):
        joined = " ".join(bullet_text(line) for _, line in blocks)
        # Le point sert aussi de séparateur (« Sourcing. Onboarding ») ; on ne
        # coupe pas « Node.js » ni « Power BI » car il n'y a pas d'espace.
        for part in re.split(r"[,;]\s*|\.\s+(?=[A-ZÀ-Ý])", joined):
            add(part)
    else:
        for _, line in blocks:
            add(bullet_text(line))
    return out


def certifications(lines: list[str], hs: list[Heading], consumed: set[int],
                   known_skills: set[str] | None = None) -> list[str]:
    """Lignes de la section certifications, hors blocs déjà consommés.

    Dans une sidebar, une continuation de puce peut atterrir ici : le texte
    « LinkedIn Recruiter » y ressemble à une certification mais figure déjà
    dans les compétences. On écarte donc les valeurs connues comme
    compétences.
    """
    out: list[str] = []
    seen: set[str] = set()
    known_skills = known_skills or set()
    for i, line in sections.flatten(sections.ranges(lines, hs).get("certifications", [])):
        if i in consumed or headings.detect(line):
            continue
        value = _clean_candidate(line)
        if not value or "@" in value or "|" in value:
            continue
        if contact.phone(value) or not 1 <= len(words(value)) <= 8:
            continue
        if _YEAR_RANGE.match(value) or _LEVEL_ONLY.match(value):
            continue
        k = key(value)
        if k and k not in seen and k not in known_skills:
            seen.add(k)
            out.append(value)
    return out
