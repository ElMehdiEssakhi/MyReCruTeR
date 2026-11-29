"""Métriques de comparaison entre le texte extrait et la vérité (JSON)."""
import re
from collections import Counter

import jiwer
from rapidfuzz import fuzz

from common import digits, normalize


def reference_fields(cv: dict) -> list[tuple[str, str]]:
    """Champs clés à retrouver : (type, valeur). type = 'text' ou 'phone'."""
    f = [("text", cv["identity"]["full_name"]), ("text", cv["identity"]["email"]),
         ("phone", cv["identity"]["phone"]), ("text", cv["identity"]["city"])]
    for e in cv["experiences"]:
        f += [("text", e["title"]), ("text", e["company"]), ("text", e["start"])]
    for d in cv["education"]:
        f += [("text", d["degree"]), ("text", d["institution"])]
    f += [("text", s) for s in cv["skills"]]
    f += [("text", l["name"]) for l in cv["languages"]]
    f += [("text", c) for c in cv["certifications"]]
    return f


def reference_text(cv: dict) -> str:
    """Texte de référence linéaire (ordre du template une colonne)."""
    parts = [cv["identity"]["full_name"], cv["identity"]["email"], cv["identity"]["phone"],
             f'{cv["identity"]["city"]}, {cv["identity"]["country"]}', cv["summary"]]
    for e in cv["experiences"]:
        parts += [f'{e["title"]} {e["company"]}', f'{e["start"]} {e["end"]}'] + e["bullets"]
    for d in cv["education"]:
        parts.append(f'{d["degree"]} {d["institution"]} {d["start_year"]} {d["end_year"]}')
    parts += [", ".join(cv["skills"])]
    parts += [f'{l["name"]} {l["level"]}' for l in cv["languages"]] + cv["certifications"]
    return " ".join(p for p in parts if p)


def _found(value: str, kind: str, text_norm: str, text_digits: str, fuzzy: bool) -> bool:
    if kind == "phone":
        d = digits(value)
        return d[-9:] in text_digits            # on compare les 9 derniers chiffres (indépendant du format)
    v = normalize(value)
    if not v:
        return True
    if re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text_norm):
        return True
    return fuzzy and len(v) >= 5 and fuzz.partial_ratio(v, text_norm) >= 88


def field_recall(cv: dict, extracted: str, fuzzy: bool = False) -> float:
    t, td = normalize(extracted), digits(extracted)
    fields = reference_fields(cv)
    return sum(_found(v, k, t, td, fuzzy) for k, v in fields) / len(fields)


def token_f1(reference: str, hypothesis: str) -> float:
    """F1 sur les mots (sans ordre) : robuste aux colonnes lues dans un ordre différent."""
    r, h = Counter(normalize(reference).split()), Counter(normalize(hypothesis).split())
    overlap = sum((r & h).values())
    if not overlap:
        return 0.0
    p, rec = overlap / sum(h.values()), overlap / sum(r.values())
    return 2 * p * rec / (p + rec)


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not hyp:
        return 1.0
    return jiwer.cer(ref, hyp)


def experience_order(cv: dict, extracted: str) -> float:
    """1.0 si les entreprises apparaissent dans l'ordre du CV (ordre de lecture des blocs).
    Mesure indépendante du template. NaN si moins de 2 expériences retrouvées."""
    t = normalize(extracted)
    pos = []
    for e in cv["experiences"]:
        i = t.find(normalize(e["company"]))
        if i >= 0:
            pos.append(i)
    if len(pos) < 2:
        return float("nan")
    pairs = [(a, b) for a in range(len(pos)) for b in range(a + 1, len(pos))]
    return sum(pos[a] < pos[b] for a, b in pairs) / len(pairs)


def all_metrics(cv: dict, extracted: str) -> dict:
    ref = reference_text(cv)
    return dict(
        cer=cer(ref, extracted),
        token_f1=token_f1(ref, extracted),
        field_recall=field_recall(cv, extracted),
        field_recall_fuzzy=field_recall(cv, extracted, fuzzy=True),
        exp_order=experience_order(cv, extracted),
        n_chars=len(extracted),
    )
