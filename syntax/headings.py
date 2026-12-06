"""Détection des titres de section (français et anglais).

Un titre est une *ligne entière* qui correspond à un libellé connu, après
normalisation (accents, casse, ponctuation). C'est volontairement strict : une
sous-chaîne comme ``formation`` dans une phrase ne doit pas ouvrir une section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .preprocess import key, strip_accents, words

# Libellés observés + synonymes courants. La clé est l'identifiant de section.
LABELS: dict[str, dict[str, tuple[str, ...]]] = {
    "fr": {
        "contact": ("contact", "coordonnees", "informations personnelles"),
        "summary": ("profil", "resume", "a propos", "objectif", "presentation"),
        "experience": ("experience professionnelle", "experiences professionnelles",
                       "experience", "experiences", "parcours professionnel"),
        "education": ("formation", "education", "etudes", "parcours academique"),
        "skills": ("competences", "competences techniques", "competences cles"),
        "languages": ("langues", "langues parlees"),
        "certifications": ("certifications", "certificats", "certifications obtenues"),
    },
    "en": {
        "contact": ("contact", "contact details", "personal information"),
        "summary": ("summary", "profile", "about", "about me", "objective"),
        "experience": ("work experience", "professional experience", "experience",
                       "employment history", "work history"),
        "education": ("education", "academic background", "qualifications"),
        "skills": ("skills", "technical skills", "core skills", "key skills"),
        "languages": ("languages", "language skills"),
        "certifications": ("certifications", "certificates", "licenses"),
    },
}
_SECTION_ORDER = ("summary", "experience", "education", "skills", "languages",
                  "certifications")

# Un titre doit être suivi d'un contenu plausible. Sert à écarter un mot de
# compétence qui porte le même nom qu'une section (« Formation » dans une
# grille de compétences, par exemple).
_YEAR_RANGE = re.compile(r"\b(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}\b")
_DATE = re.compile(
    r"\b\d{4}-\d{2}\b|\b\d{1,2}/\d{4}\b|"
    r"(?:janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|"
    r"novembre|decembre|january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+\d{4}",
    re.IGNORECASE,
)
_LOOKAHEAD = 6


@dataclass(frozen=True)
class Heading:
    index: int
    section: str
    text: str


def _tables(lang: str | None = None):
    langs = (lang,) if lang in LABELS else tuple(LABELS)
    return [
        (section, key(label))
        for code in langs
        for section, labels in LABELS[code].items()
        for label in labels
    ]


def detect(line: str, *, lang: str | None = None) -> str | None:
    """Renvoie la section si la ligne *est* un titre, sinon ``None``."""
    value = key(line).rstrip(":")
    if not value or len(words(value)) > 5:
        return None
    best: tuple[int, str] | None = None
    for section, label in _tables(lang):
        if value == label and (best is None or len(label) > best[0]):
            best = (len(label), section)
    return best[1] if best else None


def find(lines: list[str], *, lang: str | None = None) -> list[Heading]:
    found: list[Heading] = []
    for i, line in enumerate(lines):
        section = detect(line, lang=lang)
        if section:
            found.append(Heading(i, section, line))
    return found


def validate(lines: list[str], hs: list[Heading]) -> list[Heading]:
    """Écarte les faux titres : un mot de contenu qui ressemble à un libellé.

    ``Formation`` est à la fois un titre de section et une compétence possible.
    Un vrai titre est suivi, dans les lignes qui suivent, d'un contenu de sa
    nature (des années pour la formation, des dates pour l'expérience). Le
    contrôle regarde quelques lignes au-delà du titre suivant, car dans une
    sidebar le contenu de la colonne latérale peut s'intercaler.
    """
    ordered = sorted(hs, key=lambda h: h.index)
    kept: list[Heading] = []
    for heading in ordered:
        start = heading.index + 1
        window = strip_accents("\n".join(lines[start:start + _LOOKAHEAD]))
        if heading.section == "education" and not _YEAR_RANGE.search(window):
            continue
        if heading.section == "experience" and not _DATE.search(window):
            continue
        kept.append(heading)
    return kept


def canonical_rank(section: str) -> int:
    try:
        return _SECTION_ORDER.index(section)
    except ValueError:
        return -1


def guess_lang(lines: list[str], headings: list[Heading] | None = None) -> str:
    """Devine ``fr`` ou ``en`` par les mots outils et les titres reconnus."""
    headings = headings if headings is not None else find(lines)
    text = " " + " ".join(key(line) for line in lines) + " "
    fr = sum(text.count(f" {w} ") for w in ("avec", "des", "les", "pour", "ans",
                                             "professionnelle", "formation",
                                             "competences", "langues", "present"))
    en = sum(text.count(f" {w} ") for w in ("with", "and", "the", "years",
                                             "work", "education", "skills",
                                             "languages", "present", "using"))
    for h in headings:
        norm = key(h.text)
        if norm in {key(x) for x in LABELS["fr"].get(h.section, ())}:
            fr += 2
        if norm in {key(x) for x in LABELS["en"].get(h.section, ())}:
            en += 2
    return "en" if en > fr else "fr"


def is_interleaved(headings: list[Heading]) -> bool:
    """Vrai si l'ordre des sections trahit deux colonnes fusionnées.

    Dans un document linéaire, les sections suivent l'ordre canonique. Dans le
    template ``sidebar``, les titres de la colonne latérale (contact,
    compétences, langues, certifications) alternent avec ceux du corps.
    """
    main = [h for h in headings if h.section != "contact"]
    ranks = [canonical_rank(h.section) for h in main]
    ranks = [r for r in ranks if r >= 0]
    return any(b < a for a, b in zip(ranks, ranks[1:]))
