"""Schéma de sortie, aligné sur la vérité terrain de ``cv_benchmark``.

Les mêmes clés que ``cv_benchmark/data/json/*.json`` sont utilisées pour que la
comparaison soit directe, sans table de correspondance :

    identity{full_name,email,phone,city,country}
    summary
    experiences[{title,company,start,end,bullets[]}]
    education[{degree,institution,start_year,end_year}]
    skills[]
    languages[{name,level}]
    certifications[]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Identity:
    full_name: str = ""
    email: str = ""
    phone: str = ""
    city: str = ""
    country: str = ""


@dataclass
class Experience:
    title: str = ""
    company: str = ""
    start: str = ""
    end: str = ""
    bullets: list[str] = field(default_factory=list)


@dataclass
class Education:
    degree: str = ""
    institution: str = ""
    start_year: str = ""
    end_year: str = ""


@dataclass
class Language:
    name: str = ""
    level: str = ""


@dataclass
class CV:
    identity: Identity = field(default_factory=Identity)
    summary: str = ""
    experiences: list[Experience] = field(default_factory=list)
    education: list[Education] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    languages: list[Language] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def empty() -> dict:
    """Document vide, pratique pour un parseur qui n'a rien trouvé."""
    return CV().to_dict()


def from_dict(data: dict) -> CV:
    """Construit un ``CV`` depuis un dict (tolérant aux clés manquantes)."""
    identity = Identity(**{k: v for k, v in (data.get("identity") or {}).items()
                           if k in Identity.__dataclass_fields__})
    experiences = [
        Experience(
            title=e.get("title", ""), company=e.get("company", ""),
            start=e.get("start", ""), end=e.get("end", ""),
            bullets=list(e.get("bullets") or []),
        )
        for e in data.get("experiences") or []
    ]
    education = [
        Education(
            degree=d.get("degree", ""), institution=d.get("institution", ""),
            start_year=str(d.get("start_year", "") or ""),
            end_year=str(d.get("end_year", "") or ""),
        )
        for d in data.get("education") or []
    ]
    languages = [
        Language(name=l.get("name", ""), level=l.get("level", ""))
        for l in data.get("languages") or []
    ]
    return CV(
        identity=identity,
        summary=data.get("summary", "") or "",
        experiences=experiences,
        education=education,
        skills=list(data.get("skills") or []),
        languages=languages,
        certifications=list(data.get("certifications") or []),
    )
