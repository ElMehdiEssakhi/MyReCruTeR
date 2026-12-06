"""Expériences et formation : reconstruire des blocs à partir d'ancres de dates.

Les trois mises en page du corpus écrivent les dates différemment :

- ``one_column`` : ``Titre - Entreprise`` puis ``2023-10 - Présent`` ;
- ``sidebar``    : ``Titre`` puis ``Entreprise | 2023-10 - Présent`` ;
- ``table``      : ``2023-10`` / ``Titre`` / ``Présent`` / ``Entreprise``.

Toutes ont en commun une **ancre fiable** : l'intervalle de dates. Le parseur
cherche donc les intervalles, puis remonte ou descend de quelques lignes pour
trouver le titre et l'entreprise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .headings import Heading
from .preprocess import is_bullet, key, words

_MONTHS = ("janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|"
           "octobre|novembre|d[ée]cembre|january|february|march|april|may|june|"
           "july|august|september|october|november|december")

_DATE = rf"(?:\d{{4}}-\d{{2}}|\d{{1,2}}/\d{{4}}|(?:{_MONTHS})\s+\d{{4}})"
_PRESENT = r"(?:present|présent|aujourd'hui|currently|now)"
_DATE_ONLY = re.compile(rf"^{_DATE}$", re.IGNORECASE)
_PRESENT_ONLY = re.compile(rf"^{_PRESENT}$", re.IGNORECASE)
_RANGE = re.compile(rf"({_DATE})\s*-\s*({_DATE}|{_PRESENT})", re.IGNORECASE)
_YEAR_RANGE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*-\s*((?:19|20)\d{2})(?!\d)")

_EDU_INLINE = re.compile(
    r"^(?P<degree>.+?),\s*(?P<institution>.+?)\s*"
    r"\((?P<start>(?:19|20)\d{2})\s*-\s*(?P<end>(?:19|20)\d{2})\)\s*$"
)
_EDU_PIPE = re.compile(
    r"^(?P<institution>.+?)\s*\|\s*"
    r"(?P<start>(?:19|20)\d{2})\s*-\s*(?P<end>(?:19|20)\d{2})\s*$"
)

# Vocabulaire des diplômes, pour les distinguer d'une certification intercalée.
_DEGREE_HINTS = re.compile(
    r"(?:licenc|master|baccalaur|dipl[oô]m|docteur|doctor|phd|ing[eé]ni|"
    r"engineer|degree|school|bts|dut|deug|mba|bachelor)",
    re.IGNORECASE,
)


@dataclass
class Timeline:
    experiences: list[dict]
    education: list[dict]
    consumed: set[int]


def _is_heading(line: str, heading_indices: set[int], index: int) -> bool:
    return index in heading_indices


def _short(value: str, limit: int = 8) -> bool:
    return 0 < len(words(value)) <= limit


def _plausible_title(value: str) -> bool:
    if not value or "@" in value or "|" in value or _RANGE.search(value):
        return False
    if _YEAR_RANGE.search(value):
        return False
    return _short(value, 8)


def _prev_title(lines: list[str], start: int, skip: set[int],
                heading_indices: set[int],
                used: set[str] | None = None) -> tuple[int, str] | None:
    """Remonte vers le titre, en sautant les lignes de la colonne latérale.

    Dans la colonne latérale, une certification peut s'intercaler entre le
    titre et la ligne ``Entreprise | dates`` : ``Titre`` / ``Certification`` /
    ``Entreprise | dates``. Les deux lignes sont plausibles. On privilégie
    alors un intitulé déjà rencontré dans le document : un CV répète souvent le
    même poste, une certification ne porte pas le nom d'un poste.
    """
    candidates: list[tuple[int, str]] = []
    for j in range(start - 1, max(-1, start - 6), -1):
        if j in skip or j in heading_indices:
            continue
        line = lines[j]
        if not line or _RANGE.search(line) or "@" in line:
            continue
        if is_bullet(line) and len(words(line)) <= 5:
            continue                      # compétence de la colonne latérale
        if re.match(r"^[A-Za-zÀ-ÿ' -]+\s*-\s*[ABC][12]$", line):
            continue                      # langue
        if _short(line) and _plausible_title(line):
            candidates.append((j, line))
            if len(candidates) == 3:
                break
    if not candidates:
        return None
    if used:
        for index, line in candidates:
            if key(line) in used:
                return index, line
    return candidates[0]


def _degree_near(lines: list[str], start: int, skip: set[int],
                 heading_indices: set[int]) -> tuple[int, str] | None:
    """Diplôme le plus proche en remontant, en sautant les certifications.

    Dans une sidebar, une certification s'intercale entre le diplôme et
    ``Établissement | années`` : ``High School Diploma`` / ``PMP`` /
    ``International School | 2009 - 2011``. Le diplôme est reconnu à son
    vocabulaire, la certification n'en a pas.
    """
    for j in range(start - 1, max(-1, start - 5), -1):
        if j in skip or j in heading_indices:
            continue
        line = lines[j]
        if not line or _RANGE.search(line) or "@" in line or is_bullet(line):
            continue
        if _plausible_title(line) and _DEGREE_HINTS.search(line):
            return j, line
    return None


def _education(lines: list[str], heading_indices: set[int]) -> Timeline:
    out: list[dict] = []
    consumed: set[int] = set()
    n = len(lines)
    i = 0
    while i < n:
        if i in heading_indices or i in consumed:
            i += 1
            continue
        line = lines[i]

        m = _EDU_INLINE.match(line)
        if m:
            out.append(dict(degree=m.group("degree").strip(),
                            institution=m.group("institution").strip(),
                            start_year=m.group("start"), end_year=m.group("end")))
            consumed.add(i)
            i += 1
            continue

        m = _EDU_PIPE.match(line)
        if m:
            prev = (_degree_near(lines, i, consumed, heading_indices)
                    or _prev_title(lines, i, consumed, heading_indices))
            if prev:
                degree_i, degree = prev
                out.append(dict(degree=degree.strip(),
                                institution=m.group("institution").strip(),
                                start_year=m.group("start"), end_year=m.group("end")))
                consumed.update({degree_i, i})
                i += 1
                continue

        m = _YEAR_RANGE.fullmatch(line.strip())
        if m:
            # table : l'ordre des cellules varie selon le rendu et l'OCR
            # (« diplôme / dates / établissement » ou « dates / diplôme /
            # établissement »). On prend le diplôme au plus près, avant s'il
            # existe, sinon après.
            degree_i = inst_i = None
            for j in range(i - 1, max(-1, i - 3), -1):
                if j in heading_indices or j in consumed:
                    break
                candidate = lines[j]
                if _YEAR_RANGE.search(candidate) or _RANGE.search(candidate):
                    continue
                if _plausible_title(candidate):
                    degree_i = j
                break
            start_after = i + 1 if degree_i is None else degree_i + 1
            for j in range(start_after, min(n, i + 4)):
                if j in heading_indices or j in consumed:
                    continue
                candidate = lines[j]
                if _YEAR_RANGE.search(candidate) or _RANGE.search(candidate):
                    continue
                if degree_i is None and _plausible_title(candidate):
                    degree_i = j
                    continue
                if degree_i is not None and _short(candidate, 10):
                    inst_i = j
                    break
            if degree_i is not None and inst_i is not None:
                out.append(dict(degree=lines[degree_i].strip(),
                                institution=lines[inst_i].strip(),
                                start_year=m.group(1), end_year=m.group(2)))
                consumed.update({i, degree_i, inst_i})
                i += 1
                continue
        i += 1
    return Timeline([], out, consumed)


def _find_experience(lines: list[str], start: int, heading_indices: set[int],
                     consumed: set[int], interleaved: bool,
                     used_titles: set[str] | None = None
                     ) -> tuple[dict, int, set[int]] | None:
    """Reconnaît un en-tête d'expérience à partir de ``start``.

    Renvoie le bloc, l'indice de la dernière ligne de l'en-tête et les lignes
    annexes consommées (le titre, en mode ``Entreprise | dates``).
    """
    line = lines[start]
    if start in heading_indices or start in consumed or not line:
        return None

    # A. Titre - Entreprise, suivi de l'intervalle sur la ligne suivante.
    if " - " in line and not _RANGE.search(line) and "|" not in line:
        parts = [p.strip() for p in line.split(" - ", 1)]
        if len(parts) == 2 and _plausible_title(parts[0]) and _short(parts[1], 6):
            for j in range(start + 1, min(len(lines), start + 4)):
                if j in heading_indices or j in consumed:
                    continue
                m = _RANGE.fullmatch(lines[j].strip())
                if m:
                    return (dict(title=parts[0], company=parts[1],
                                 start=m.group(1), end=m.group(2), bullets=[]), j, set())

    # B. Entreprise | intervalle, précédé du titre.
    if "|" in line:
        left, _, right = line.partition("|")
        m = _RANGE.search(right)
        if m and _short(left, 6):
            prev = _prev_title(lines, start, consumed, heading_indices, used_titles)
            if prev:
                title_i, title = prev
                return (dict(title=title.strip(), company=left.strip(),
                             start=m.group(1), end=m.group(2), bullets=[]),
                        start, {title_i})

    # C. table : date / titre / date|présent / entreprise.
    if _DATE_ONLY.match(line.strip()):
        if start + 3 < len(lines):
            title_i = start + 1
            end_i = start + 2
            company_i = start + 3
            if (title_i not in heading_indices and end_i not in heading_indices
                    and company_i not in heading_indices
                    and _plausible_title(lines[title_i])
                    and (_DATE_ONLY.match(lines[end_i].strip())
                         or _PRESENT_ONLY.match(lines[end_i].strip()))
                    and _short(lines[company_i], 6)
                    and not _RANGE.search(lines[company_i])):
                return (dict(title=lines[title_i].strip(),
                             company=lines[company_i].strip(),
                             start=line.strip(), end=lines[end_i].strip(),
                             bullets=[]), company_i, set())
    return None


_SIDE_SECTIONS = {"contact", "skills", "languages", "certifications"}


def _collect_bullets(lines: list[str], start: int, hs, heading_indices: set[int],
                     consumed: set[int], interleaved: bool,
                     used_titles: set[str] | None = None
                     ) -> tuple[list[tuple[int, str]], int, set[int]]:
    """Puces d'une expérience, en traversant la colonne latérale si besoin."""
    by_index = {h.index: h.section for h in hs}
    bullets: list[tuple[int, str]] = []
    used: set[int] = set()
    i = start
    while i < len(lines):
        section = by_index.get(i)
        if section:
            if interleaved and section in _SIDE_SECTIONS:
                i += 1                 # titre de la colonne latérale : on continue
                continue
            break
        if _find_experience(lines, i, heading_indices, consumed,
                            interleaved, used_titles) is not None:
            break                      # début de l'expérience suivante
        line = lines[i]
        if not is_bullet(line):
            if interleaved and (_short(line, 5) or "@" in line):
                i += 1                 # certification / langue / titre suivant
                continue
            break
        text = line.lstrip("•●▪◦·").strip()
        if not text:
            i += 1
            continue
        if interleaved and len(words(text)) <= 5:
            i += 1                     # compétence intercalée, pas une puce
            continue
        bullets.append((i, text))
        used.add(i)
        i += 1
    return bullets, i, used


# Mots qui laissent une phrase inachevée : la suite est sur la ligne suivante,
# éventuellement séparée par un titre de colonne latérale.
_DANGLING = {"de", "du", "des", "la", "le", "les", "et", "ou", "a", "au",
             "aux", "en", "pour", "avec", "dans", "sur", "par", "and", "of",
             "the", "with", "for", "in", "to", "on", "at"}


def _join_orphans(lines: list[str], heading_indices: set[int],
                  consumed: set[int], experiences: list[dict],
                  origins: dict[int, tuple[int, int]],
                  known_skills: set[str] | None = None) -> None:
    """Recolle une puce coupée par un retour à la ligne de la colonne étroite.

    Le texte d'une puce peut se poursuivre sur la ligne suivante, sans puce,
    et cette ligne peut être séparée du reste par un titre de la colonne
    latérale. On ne recolle que si la puce se termine par un mot de liaison, ou
    si la ligne orpheline complète exactement un nom de compétence déjà
    reconnu (« LinkedIn » + « Recruiter »). Seuls des titres peuvent séparer
    les deux lignes : le risque de faux rattachement reste alors limité.
    """
    known_skills = known_skills or set()
    for i, line in enumerate(lines):
        if i in consumed or i in heading_indices or is_bullet(line):
            continue
        if not 1 <= len(words(line)) <= 3 or any(ch.isdigit() for ch in line):
            continue
        before = [j for j in origins if j < i]
        if not before:
            continue
        j = max(before)
        exp_i, k = origins[j]
        text = experiences[exp_i]["bullets"][k]
        tokens = key(text).split()
        if not tokens:
            continue
        between = [m for m in range(j + 1, i)
                   if m not in heading_indices and m not in consumed]
        if between:
            continue
        dangling = tokens[-1] in _DANGLING
        completes = f"{tokens[-1]} {key(line)}".strip() in known_skills
        if not (dangling or completes):
            continue
        experiences[exp_i]["bullets"][k] = f"{text} {line.strip()}"
        consumed.add(i)


def timeline(lines: list[str], headings: list[Heading], *, interleaved: bool,
             skills: list[str] | None = None) -> Timeline:
    heading_indices = {h.index for h in headings}
    edu = _education(lines, heading_indices)
    consumed = set(edu.consumed)
    experiences: list[dict] = []
    consumed_exp: set[int] = set()
    used_titles: set[str] = set()
    origins: dict[int, tuple[int, int]] = {}

    i = 0
    while i < len(lines):
        if i in heading_indices or i in consumed:
            i += 1
            continue
        found = _find_experience(lines, i, heading_indices, consumed | consumed_exp,
                                 interleaved, used_titles)
        if not found:
            i += 1
            continue
        experience, header_end, extra = found
        bullets, after, used = _collect_bullets(
            lines, header_end + 1, headings, heading_indices,
            consumed | consumed_exp, interleaved, used_titles)
        experience["bullets"] = [text for _, text in bullets]
        experiences.append(experience)
        exp_i = len(experiences) - 1
        for k, (line_i, _) in enumerate(bullets):
            origins[line_i] = (exp_i, k)
        used_titles.add(key(experience["title"]))
        consumed_exp.update(range(i, header_end + 1))
        consumed_exp.update(extra)
        consumed_exp.update(used)
        i = max(i + 1, after)
    consumed_all = consumed | consumed_exp
    _join_orphans(lines, heading_indices, consumed_all, experiences, origins,
                  {key(s) for s in (skills or [])})
    return Timeline(experiences, edu.education, consumed_all)
