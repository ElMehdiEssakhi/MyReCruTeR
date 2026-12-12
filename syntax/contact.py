"""Champs d'identité : nom, e-mail, téléphone, ville, pays.

Ces champs sont reconnus par leur *forme*, pas par leur position : un e-mail
reste un e-mail même si la colonne latérale l'a déplacé au milieu du texte.
"""
from __future__ import annotations

import re

from . import headings
from .preprocess import digits, strip_accents, strip_glyphs

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

# Suite de chiffres et de séparateurs, assez longue pour un téléphone.
_PHONE_RE = re.compile(r"\+?\(?\d[ \t\d().\-]{6,}\d")
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}\b")
# « 2021-11 » : une date mensuelle, jamais un numéro de téléphone.
_MONTH_DATE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-/]\s*(?:0[1-9]|1[0-2])\b")

_CITY_LINE_RE = re.compile(
    r"^([A-ZÀ-Ý][\w'’ .\-]{1,30})[.,;]\s*([A-ZÀ-Ý][\w'’ .\-]{1,30})$"
)
_NAME_RE = re.compile(r"^[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.\-]*(?:\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.\-]*){1,3}$")

# Mots qui trahissent un intitulé de poste, pas un nom.
_JOB_WORDS = {
    "developpeur", "developpeuse", "ingenieur", "analyste", "manager", "chef",
    "charge", "chargee", "consultant", "comptable", "auditeur", "responsable",
    "data", "scientist", "engineer", "developer", "analyst", "officer",
    "specialist", "consultant", "intern", "stagiaire",
}
_NON_NAMES = {"curriculum vitae", "cv", "resume"}


def email(text: str) -> str:
    match = EMAIL_RE.search(text)
    return match.group(0) if match else ""


def phone(text: str) -> str:
    """Premier numéro plausible : 9 à 15 chiffres, hors date et intervalle d'années."""
    for match in _PHONE_RE.finditer(text):
        candidate = match.group(0).strip(" .-")
        if _YEAR_RANGE_RE.fullmatch(candidate):
            continue
        if _MONTH_DATE_RE.search(candidate):
            continue
        n = len(digits(candidate))
        if 9 <= n <= 15:
            return candidate
    return ""


def _city_pair(value: str) -> tuple[str, str] | None:
    value = value.strip(" .-|")
    if "@" in value or any(ch.isdigit() for ch in value):
        return None
    match = _CITY_LINE_RE.match(value)
    if not match:
        return None
    city, country = (part.strip() for part in match.groups())
    if any(len(part.split()) > 3 for part in (city, country)):
        return None
    return city, country


def city_country(lines: list[str], *, lang: str | None = None) -> tuple[str, str]:
    """Ville et pays, du plus explicite (glyphe ``⌂``) au plus générique."""
    # 1. Ligne de contact explicite : « ⌂ Casablanca, Maroc ». Le glyphe ne
    #    trompe pas, même si l'ordre de lecture a renvoyé le bandeau en fin de
    #    texte : on le cherche donc partout avant de revenir en tête de page.
    for line in lines:
        if "⌂" in line:
            pair = _city_pair(strip_glyphs(line))
            if pair:
                return pair

    # 2. Segment « Ville, Pays » d'une ligne de contact, priorité au haut de page.
    for line in lines[:10]:
        heading = headings.detect(line, lang=lang)
        if heading:
            continue
        for segment in line.split("|"):
            pair = _city_pair(strip_glyphs(segment))
            if pair:
                return pair
    return "", ""


def full_name(lines: list[str], *, lang: str | None = None) -> str:
    """Premier nom plausible dans l'en-tête (2 à 4 mots, pas de chiffre)."""
    for pos, line in enumerate(lines[:6]):
        value = strip_glyphs(line).strip()
        if not value or headings.detect(value, lang=lang):
            continue
        if "@" in value or EMAIL_RE.search(value):
            continue
        if digits(value):
            continue
        if _city_pair(value):
            continue
        if strip_accents(value).strip(" .") in _NON_NAMES:
            continue
        tokens = value.split()
        if len(tokens) == 1:
            # Prénom et nom collés par l'OCR (« SOUFIANEALAOUI ») : un seul
            # jeton assez long, en tête de page, sans ponctuation.
            if pos > 2 or len(value) < 6 or not value.replace(" ", "").isalpha():
                continue
            return value
        if not _NAME_RE.match(value):
            continue
        if len(tokens) > 4:
            continue
        if any(strip_accents(token) in _JOB_WORDS for token in tokens):
            continue
        # Un nom est capitalisé (ou entièrement en majuscules).
        if not all(token[0].isupper() or token.isupper() for token in tokens):
            continue
        return value.title() if value.isupper() else value
    return ""


def extract(lines: list[str], *, lang: str | None = None) -> dict:
    text = "\n".join(lines)
    city, country = city_country(lines, lang=lang)
    return {
        "full_name": full_name(lines, lang=lang),
        "email": email(text),
        "phone": phone(text),
        "city": city,
        "country": country,
    }
