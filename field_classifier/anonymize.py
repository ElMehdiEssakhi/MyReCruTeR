"""Retrait des données personnelles d'un texte de CV.

Heuristique : elle réduit le risque mais ne le supprime pas. Chaque texte doit
être relu (colonne ``pii_reviewed``) avant l'entraînement.
"""
from __future__ import annotations

import re

from syntax import parse_document

from .baseline import KEYWORDS
from .textutil import fold

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com\S*", re.I)
PHONE = re.compile(r"(?<![\w/])\+?\(?\d[\d .()\-]{7,}\d(?![\w/])")
CIN = re.compile(r"\b[A-Z]{1,2}\s?\d{5,8}\b")
DROP_LINE = re.compile(
    r"^\W*(adresse|address|ne\(?e?\)? le|date (et lieu )?de naissance|"
    r"date of birth|birth ?date|nationalite|nationality|situation (familiale|"
    r"matrimoniale)|etat civil|marital status|age\b|sexe|gender|cin\b|cnss|"
    r"passe?port)")
STREET = re.compile(r"\b(rue|avenue|av\.|bd|boulevard|lotissement|lot|hay|"
                    r"quartier|residence|appt|appartement|street)\b")


def phones(text: str) -> list[str]:
    found = (re.sub(r"\D", "", m) for m in PHONE.findall(text))
    return [d[-9:] for d in found if 9 <= len(d) <= 15]


def _phone_sub(match: re.Match) -> str:
    n = len(re.sub(r"\D", "", match.group()))
    return " " if 9 <= n <= 15 else match.group()


def _name_tokens(text: str) -> set[str]:
    name = parse_document(text).data["identity"]["full_name"]
    tokens = {t for t in re.findall(r"\w+", fold(name)) if len(t) >= 3}
    jobs = {w for words in KEYWORDS.values() for k in words for w in k.split()}
    # Le parseur prend parfois un intitulé de poste pour un nom.
    return set() if tokens & jobs else tokens


def anonymize(text: str) -> str:
    names = _name_tokens(text)
    text = URL.sub(" ", EMAIL.sub(" ", text))
    kept = []
    for line in text.splitlines():
        low = fold(line).strip()
        if DROP_LINE.match(low) or (STREET.search(low) and re.search(r"\d", low)):
            continue
        line = CIN.sub(" ", PHONE.sub(_phone_sub, line))
        line = re.sub(r"\w+", lambda m: " " if fold(m.group()) in names
                      else m.group(), line)
        if line.strip():
            kept.append(line.strip())
    return "\n".join(kept)
