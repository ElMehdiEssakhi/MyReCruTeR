"""Analyse de syntaxe : du texte brut d'un CV vers des champs structurés.

    from syntax import parse

    cv = parse(open("cv.txt", encoding="utf-8").read())
    cv["identity"]["email"]        # "sara.fassi@yahoo.fr"
    cv["experiences"][0]["company"]  # "OCP Group"

Le parseur est indépendant de l'extraction : il ne connaît ni PyMuPDF ni
RapidOCR, et accepte n'importe quel texte (Digital, OCR, copier-coller).

Le schéma de sortie est celui de ``cv_benchmark/data/json/*.json``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import contact, headings, lists, summary, timeline
from .preprocess import key, lines as split_lines
from .schema import from_dict

__all__ = ["Document", "parse", "parse_document"]


@dataclass
class Document:
    data: dict
    lang: str = "fr"
    confidence: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    interleaved: bool = False


def _confidence(data: dict, hs) -> dict[str, float]:
    present = {h.section for h in hs}
    identity = data["identity"]
    scores = {
        "identity": sum(bool(v) for v in identity.values()) / len(identity),
        "summary": 1.0 if not ("summary" in present and not data["summary"]) else 0.0,
        "experiences": 1.0 if not ("experience" in present and not data["experiences"]) else 0.0,
        "education": 1.0 if not ("education" in present and not data["education"]) else 0.0,
        "skills": 1.0 if not ("skills" in present and not data["skills"]) else 0.0,
        "languages": 1.0 if not ("languages" in present and not data["languages"]) else 0.0,
        "certifications": (1.0 if not ("certifications" in present
                                        and not data["certifications"]) else 0.0),
    }
    return scores


def parse_document(text: str, *, lang: str | None = None,
                   layout: str | None = None) -> Document:
    """Analyse complète, avec langue, confiance par section et avertissements."""
    src = split_lines(text)
    warnings: list[str] = []

    detected = headings.find(src)
    detected = headings.validate(src, detected)
    guessed = lang or headings.guess_lang(src, detected)
    hs = headings.validate(src, headings.find(src, lang=guessed))
    interleaved = headings.is_interleaved(hs)
    if interleaved:
        warnings.append("colonnes fusionnées : sections reconstruites par la forme")
    if layout and layout != "linear":
        warnings.append(f"mise en page '{layout}' non exploitée en v1 (texte seul)")

    provisional = lists.skills(src, hs, interleaved=interleaved, excluded=set())
    tl = timeline.timeline(src, hs, interleaved=interleaved, skills=provisional)
    skills = lists.skills(src, hs, interleaved=interleaved, excluded=tl.consumed)
    certs = lists.certifications(src, hs, tl.consumed,
                                 known_skills={key(s) for s in skills})
    identity = contact.extract(src, lang=guessed)
    data = dict(
        identity=identity,
        summary=summary.extract(src, hs),
        experiences=tl.experiences,
        education=tl.education,
        skills=skills,
        languages=lists.languages(src, hs),
        certifications=certs,
    )

    for name, value in data.items():
        if name in {"languages", "certifications", "experiences", "education"}:
            if any(not any(item.values() if isinstance(item, dict) else item)
                   for item in value):
                warnings.append(f"{name} : entrée vide")
        elif not value and name != "summary":
            warnings.append(f"{name} : vide")

    return Document(data=data, lang=guessed, confidence=_confidence(data, hs),
                    warnings=warnings, interleaved=interleaved)


def parse(text: str, *, lang: str | None = None, layout: str | None = None,
          refine=None, refine_below: float = 0.5) -> dict:
    """Texte de CV → dict au schéma de la vérité terrain.

    ``refine`` est le point d'extension prévu pour un repli LLM : il reçoit
    ``(texte, document)`` et renvoie un dict partiel à fusionner. Il n'est
    appelé que si une section passe sous ``refine_below``. En v1, ``refine``
    vaut ``None``.
    """
    document = parse_document(text, lang=lang, layout=layout)
    if refine is not None and min(document.confidence.values()) < refine_below:
        patch = refine(text, document.data)
        if patch:
            document.data = from_dict({**document.data, **patch}).to_dict()
    return document.data
