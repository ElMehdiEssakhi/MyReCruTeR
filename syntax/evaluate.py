"""Évaluation champ par champ : prédiction structurée vs vérité terrain.

Deux niveaux sont mesurés séparément :

- la **présence** d'un champ (bonne valeur, au bon endroit) ;
- l'**affectation** (la bonne entreprise est associée à la bonne date).

C'est ce second point que ``field_recall`` de ``cv_benchmark`` ne mesure pas : il
vérifie qu'une valeur apparaît quelque part, pas qu'elle est rattachée au bon
objet. Un score par section empêche aussi une moyenne flatteuse de cacher un
échec localisé (sidebar, scans, etc.).
"""
from __future__ import annotations

from collections import Counter

from .preprocess import compact, key

IDENTITY_FIELDS = ("full_name", "email", "phone", "city", "country")


def _value(text: str) -> str:
    # Sans espaces : un OCR peut coller deux mots (« enInformatique »).
    return compact(text)


def _token_f1(gold: str, pred: str) -> float:
    g, p = Counter(key(gold).split()), Counter(key(pred).split())
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    overlap = sum((g & p).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(g.values())
    return 2 * precision * recall / (precision + recall)


def _set_f1(gold: list[str], pred: list[str]) -> float:
    g = {_value(x) for x in gold if _value(x)}
    p = {_value(x) for x in pred if _value(x)}
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    overlap = len(g & p)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def _match(gold: list[dict], pred: list[dict], *keys) -> list[tuple[int, int]]:
    """Appariement glouton et bijectif, du critère le plus strict au plus souple."""
    remaining = set(range(len(pred)))
    pairs: list[tuple[int, int]] = []
    for key_fn in keys:
        for gi, g in enumerate(gold):
            if any(p[0] == gi for p in pairs):
                continue
            gk = key_fn(g)
            if any(gk):
                for pi in sorted(remaining):
                    if key_fn(pred[pi]) == gk:
                        pairs.append((gi, pi))
                        remaining.discard(pi)
                        break
    return pairs


def _exp_key(e: dict) -> tuple[str, str]:
    return _value(e.get("title", "")), _value(e.get("company", ""))


def _exp_company(e: dict) -> tuple[str, str]:
    return (_value(e.get("company", "")),)


def _exp_title(e: dict) -> tuple[str, str]:
    return (_value(e.get("title", "")),)


def _edu_key(d: dict) -> tuple[str, str]:
    return _value(d.get("degree", "")), _value(d.get("institution", ""))


def _edu_degree(d: dict) -> tuple[str, str]:
    return (_value(d.get("degree", "")),)


def _experiences(gold: list[dict], pred: list[dict]) -> dict:
    pairs = _match(gold, pred, _exp_key, _exp_company, _exp_title)
    matched = len(pairs)
    n_gold, n_pred = len(gold), len(pred)
    f1 = (2 * matched / (n_gold + n_pred)) if (n_gold + n_pred) else 1.0

    def acc(field: str) -> float:
        if not pairs:
            return 0.0
        return sum(_value(gold[g].get(field, "")) == _value(pred[p].get(field, ""))
                   for g, p in pairs) / len(pairs)

    bullets = sum(
        _set_f1(gold[g].get("bullets", []), pred[p].get("bullets", []))
        for g, p in pairs
    ) / len(pairs) if pairs else 0.0
    return {
        "f1": f1,
        "title": acc("title"),
        "company": acc("company"),
        "start": acc("start"),
        "end": acc("end"),
        "bullets_f1": bullets,
        "n_gold": n_gold,
        "n_pred": n_pred,
    }


def _education(gold: list[dict], pred: list[dict]) -> dict:
    pairs = _match(gold, pred, _edu_key, _edu_degree)
    matched = len(pairs)
    n_gold, n_pred = len(gold), len(pred)
    f1 = (2 * matched / (n_gold + n_pred)) if (n_gold + n_pred) else 1.0

    def acc(field: str) -> float:
        if not pairs:
            return 0.0
        return sum(_value(str(gold[g].get(field, ""))) == _value(str(pred[p].get(field, "")))
                   for g, p in pairs) / len(pairs)

    return {
        "f1": f1,
        "degree": acc("degree"),
        "institution": acc("institution"),
        "start_year": acc("start_year"),
        "end_year": acc("end_year"),
        "n_gold": n_gold,
        "n_pred": n_pred,
    }


def _languages(gold: list[dict], pred: list[dict]) -> dict:
    g = {_value(x.get("name", "")): _value(x.get("level", "")) for x in gold}
    p = {_value(x.get("name", "")): _value(x.get("level", "")) for x in pred}
    g.pop("", None)
    p.pop("", None)
    if not g and not p:
        return {"f1": 1.0, "level": 1.0}
    if not g or not p:
        return {"f1": 0.0, "level": 0.0}
    overlap = len(set(g) & set(p))
    precision, recall = overlap / len(p), overlap / len(g)
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    levels = (sum(g[k] == p[k] for k in set(g) & set(p)) / overlap) if overlap else 0.0
    return {"f1": f1, "level": levels}


def evaluate(gold: dict, pred: dict) -> dict:
    """Scores d'un document. Toutes les valeurs sont dans ``[0, 1]``."""
    identity = {
        field: float(_value((gold.get("identity") or {}).get(field, ""))
                     == _value((pred.get("identity") or {}).get(field, ""))
                     and bool(_value((gold.get("identity") or {}).get(field, ""))))
        for field in IDENTITY_FIELDS
    }
    identity["accuracy"] = sum(identity.values()) / len(IDENTITY_FIELDS)

    exp = _experiences(gold.get("experiences") or [], pred.get("experiences") or [])
    edu = _education(gold.get("education") or [], pred.get("education") or [])
    lang = _languages(gold.get("languages") or [], pred.get("languages") or [])
    skills = _set_f1(gold.get("skills") or [], pred.get("skills") or [])
    certs = _set_f1(gold.get("certifications") or [], pred.get("certifications") or [])
    summary = _token_f1(gold.get("summary", ""), pred.get("summary", ""))

    overall = sum([identity["accuracy"], summary, exp["f1"], edu["f1"],
                   skills, lang["f1"], certs]) / 7
    return {
        "identity": identity,
        "summary_f1": summary,
        "experiences": exp,
        "education": edu,
        "skills_f1": skills,
        "languages": lang,
        "certifications_f1": certs,
        "overall": overall,
    }


def _numeric(prefix: str, value) -> dict:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(_numeric(f"{prefix}.{k}" if prefix else k, v))
        return out
    if isinstance(value, (int, float)):
        return {prefix: float(value)}
    return {}


def aggregate(rows: list[dict]) -> dict:
    """Moyenne de chaque score numérique sur plusieurs documents."""
    flat = [_numeric("", row) for row in rows]
    keys = sorted({k for row in flat for k in row})
    return {k: sum(row.get(k, 0.0) for row in flat) / len(flat) for k in keys}
