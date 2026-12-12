"""Frozen CV contract (schema version 1).

Compatibility rules:

* keys used by ``cv_benchmark/data/json`` are unchanged: ``identity``, ``summary``,
  ``experiences``, ``education``, ``skills``, ``languages``, ``certifications``
  and the sub-keys ``start``, ``end``, ``start_year``, ``end_year``, ``name``,
  ``level``;
* every new field has a default so old documents still validate;
* deliberately absent: date of birth, nationality, marital status, photo and
  driving licence.

Parsers may return any JSON-like value. :func:`coerce_cv` never raises for
malformed data; it drops what it cannot use and records a warning containing a
field path and a type name, never the value itself.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1"

LinkKind = Literal["linkedin", "github", "portfolio", "other"]
ExperienceType = Literal["stage", "cdi", "cdd", "freelance", "simulation", "other"]
CefrLevel = Literal["A1", "A2", "B1", "B2", "C1", "C2"]

EXPERIENCE_TYPES = frozenset(
    {"stage", "cdi", "cdd", "freelance", "simulation", "other"}
)
CEFR_LEVELS = frozenset({"A1", "A2", "B1", "B2", "C1", "C2"})
_ISO_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Link(ContractModel):
    kind: LinkKind = "other"
    url: str = ""


class Identity(ContractModel):
    full_name: str = ""
    email: str = ""
    emails: list[str] = Field(default_factory=list)
    phone_raw: str = ""
    phone_e164: str | None = None
    city: str = ""
    country: str = ""
    links: list[Link] = Field(default_factory=list)


class Experience(ContractModel):
    title: str = ""
    company: str = ""
    type: ExperienceType | None = None
    location: str = ""
    start: str = ""
    end: str = ""
    start_iso: str | None = None
    end_iso: str | None = None
    is_current: bool = False
    bullets: list[str] = Field(default_factory=list)


class Project(ContractModel):
    name: str = ""
    description: str = ""
    role: str = ""
    start: str = ""
    end: str = ""
    start_iso: str | None = None
    end_iso: str | None = None
    technologies: list[str] = Field(default_factory=list)
    url: str = ""
    bullets: list[str] = Field(default_factory=list)


class Education(ContractModel):
    degree: str = ""
    field: str = ""
    institution: str = ""
    location: str = ""
    start_year: str = ""
    end_year: str = ""


class Language(ContractModel):
    name: str = ""
    level: str = ""
    level_cefr: CefrLevel | None = None


class Certification(ContractModel):
    name: str = ""
    issuer: str = ""
    year: str = ""


class CV(ContractModel):
    schema_version: ClassVar[str] = SCHEMA_VERSION

    identity: Identity = Field(default_factory=Identity)
    summary: str = ""
    experiences: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------


def _warn(warnings: list[str], path: str, expected: str, value: Any) -> None:
    # Only the type name is recorded. Never the value.
    warnings.append(f"{path}: expected {expected}, got {type(value).__name__}")


def _as_str(value: Any, path: str, warnings: list[str], default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    _warn(warnings, path, "string", value)
    return default


def _as_optional_str(
    value: Any, path: str, warnings: list[str], default: str | None = None
) -> str | None:
    if value is None:
        return default
    text = _as_str(value, path, warnings, default or "")
    return text if text != "" else default


def _as_bool(value: Any, path: str, warnings: list[str], default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "oui", "vrai"}:
            return True
        if lowered in {"false", "no", "0", "non", "faux", ""}:
            return False
    _warn(warnings, path, "boolean", value)
    return default


def _as_int(value: Any, path: str, warnings: list[str], default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    _warn(warnings, path, "integer", value)
    return default


def _as_choice(
    value: Any,
    choices: frozenset[str],
    path: str,
    warnings: list[str],
    *,
    upper: bool = False,
    lower: bool = False,
) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        candidate = value.strip()
        if upper:
            candidate = candidate.upper()
        elif lower:
            candidate = candidate.lower()
        if candidate == "":
            return None
        if candidate in choices:
            return candidate
        _warn(warnings, path, "allowed choice", value)
        return None
    _warn(warnings, path, "allowed choice", value)
    return None


def _as_iso_month(
    value: Any, path: str, warnings: list[str]
) -> str | None:
    if value is None:
        return None
    text = _as_str(value, path, warnings)
    if text == "":
        return None
    if _ISO_MONTH.fullmatch(text):
        return text
    _warn(warnings, path, "YYYY-MM", value)
    return None


def _as_items(value: Any, path: str, warnings: list[str]) -> list[Any]:
    """Normalise a value whose contract is a list.

    A lone string becomes a one-item list and is never split into characters.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value != "" else []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, (int, float)):
        return [str(value)]
    _warn(warnings, path, "list", value)
    return []


def _as_str_list(value: Any, path: str, warnings: list[str]) -> list[str]:
    result: list[str] = []
    for index, item in enumerate(_as_items(value, path, warnings)):
        item_path = f"{path}[{index}]"
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, bool):
            result.append("true" if item else "false")
        elif isinstance(item, (int, float)):
            result.append(str(item))
        elif item is None:
            _warn(warnings, item_path, "string", item)
        else:
            _warn(warnings, item_path, "string", item)
    return result


def _object_items(
    value: Any, path: str, warnings: list[str]
) -> list[tuple[int, dict[str, Any]]]:
    """Return ``(original_index, dict)`` pairs; non-dicts are dropped."""
    result: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(_as_items(value, path, warnings)):
        if isinstance(item, dict):
            result.append((index, item))
        elif isinstance(item, BaseModel):
            result.append((index, item.model_dump()))
        else:
            _warn(warnings, f"{path}[{index}]", "object", item)
    return result


def _as_links(value: Any, path: str, warnings: list[str]) -> list[Link]:
    links: list[Link] = []
    for index, item in _object_items(value, path, warnings):
        item_path = f"{path}[{index}]"
        kind = _as_choice(
            item.get("kind"), frozenset({"linkedin", "github", "portfolio", "other"}),
            f"{item_path}.kind", warnings,
        )
        links.append(
            Link(
                kind=kind or "other",  # type: ignore[arg-type]
                url=_as_str(item.get("url"), f"{item_path}.url", warnings),
            )
        )
    return links


def _as_experiences(value: Any, path: str, warnings: list[str]) -> list[Experience]:
    result: list[Experience] = []
    for index, item in _object_items(value, path, warnings):
        item_path = f"{path}[{index}]"
        result.append(
            Experience(
                title=_as_str(item.get("title"), f"{item_path}.title", warnings),
                company=_as_str(item.get("company"), f"{item_path}.company", warnings),
                type=_as_choice(
                    item.get("type"),
                    EXPERIENCE_TYPES,
                    f"{item_path}.type",
                    warnings,
                    lower=True,
                ),  # type: ignore[arg-type]
                location=_as_str(item.get("location"), f"{item_path}.location", warnings),
                start=_as_str(item.get("start"), f"{item_path}.start", warnings),
                end=_as_str(item.get("end"), f"{item_path}.end", warnings),
                start_iso=_as_iso_month(
                    item.get("start_iso"), f"{item_path}.start_iso", warnings
                ),
                end_iso=_as_iso_month(
                    item.get("end_iso"), f"{item_path}.end_iso", warnings
                ),
                is_current=_as_bool(
                    item.get("is_current"), f"{item_path}.is_current", warnings
                ),
                bullets=_as_str_list(
                    item.get("bullets"), f"{item_path}.bullets", warnings
                ),
            )
        )
    return result


def _as_projects(value: Any, path: str, warnings: list[str]) -> list[Project]:
    result: list[Project] = []
    for index, item in _object_items(value, path, warnings):
        item_path = f"{path}[{index}]"
        result.append(
            Project(
                name=_as_str(item.get("name"), f"{item_path}.name", warnings),
                description=_as_str(
                    item.get("description"), f"{item_path}.description", warnings
                ),
                role=_as_str(item.get("role"), f"{item_path}.role", warnings),
                start=_as_str(item.get("start"), f"{item_path}.start", warnings),
                end=_as_str(item.get("end"), f"{item_path}.end", warnings),
                start_iso=_as_iso_month(
                    item.get("start_iso"), f"{item_path}.start_iso", warnings
                ),
                end_iso=_as_iso_month(
                    item.get("end_iso"), f"{item_path}.end_iso", warnings
                ),
                technologies=_as_str_list(
                    item.get("technologies"), f"{item_path}.technologies", warnings
                ),
                url=_as_str(item.get("url"), f"{item_path}.url", warnings),
                bullets=_as_str_list(
                    item.get("bullets"), f"{item_path}.bullets", warnings
                ),
            )
        )
    return result


def _as_education(value: Any, path: str, warnings: list[str]) -> list[Education]:
    result: list[Education] = []
    for index, item in _object_items(value, path, warnings):
        item_path = f"{path}[{index}]"
        result.append(
            Education(
                degree=_as_str(item.get("degree"), f"{item_path}.degree", warnings),
                field=_as_str(item.get("field"), f"{item_path}.field", warnings),
                institution=_as_str(
                    item.get("institution"), f"{item_path}.institution", warnings
                ),
                location=_as_str(item.get("location"), f"{item_path}.location", warnings),
                start_year=_as_str(
                    item.get("start_year"), f"{item_path}.start_year", warnings
                ),
                end_year=_as_str(
                    item.get("end_year"), f"{item_path}.end_year", warnings
                ),
            )
        )
    return result


def _as_languages(value: Any, path: str, warnings: list[str]) -> list[Language]:
    result: list[Language] = []
    for index, item in _object_items(value, path, warnings):
        item_path = f"{path}[{index}]"
        result.append(
            Language(
                name=_as_str(item.get("name"), f"{item_path}.name", warnings),
                level=_as_str(item.get("level"), f"{item_path}.level", warnings),
                level_cefr=_as_choice(
                    item.get("level_cefr"),
                    CEFR_LEVELS,
                    f"{item_path}.level_cefr",
                    warnings,
                    upper=True,
                ),  # type: ignore[arg-type]
            )
        )
    return result


def _as_certifications(
    value: Any, path: str, warnings: list[str]
) -> list[Certification]:
    result: list[Certification] = []
    for index, item in enumerate(_as_items(value, path, warnings)):
        item_path = f"{path}[{index}]"
        # Benchmark ground truth stores certifications as plain strings.
        if isinstance(item, str):
            result.append(Certification(name=item))
            continue
        if isinstance(item, BaseModel):
            item = item.model_dump()
        if not isinstance(item, dict):
            _warn(warnings, item_path, "object or string", item)
            continue
        result.append(
            Certification(
                name=_as_str(item.get("name"), f"{item_path}.name", warnings),
                issuer=_as_str(item.get("issuer"), f"{item_path}.issuer", warnings),
                year=_as_str(item.get("year"), f"{item_path}.year", warnings),
            )
        )
    return result


def _as_identity(value: Any, path: str, warnings: list[str]) -> Identity:
    if value is None:
        return Identity()
    if isinstance(value, Identity):
        return value
    if not isinstance(value, dict):
        _warn(warnings, path, "object", value)
        return Identity()
    # ``phone`` is the key used by the existing benchmark ground truth.
    phone_value = value.get("phone_raw")
    if phone_value is None:
        phone_value = value.get("phone")
    return Identity(
        full_name=_as_str(value.get("full_name"), f"{path}.full_name", warnings),
        email=_as_str(value.get("email"), f"{path}.email", warnings),
        emails=_as_str_list(value.get("emails"), f"{path}.emails", warnings),
        phone_raw=_as_str(phone_value, f"{path}.phone_raw", warnings),
        phone_e164=_as_optional_str(
            value.get("phone_e164"), f"{path}.phone_e164", warnings
        ),
        city=_as_str(value.get("city"), f"{path}.city", warnings),
        country=_as_str(value.get("country"), f"{path}.country", warnings),
        links=_as_links(value.get("links"), f"{path}.links", warnings),
    )


def coerce_cv(raw: Any, warnings: list[str] | None = None) -> CV:
    """Build a valid :class:`CV` from arbitrary parser output.

    The function never raises for malformed input; it records path/type
    warnings instead of values.
    """
    collected: list[str] = warnings if warnings is not None else []

    if isinstance(raw, CV):
        return raw.model_copy(deep=True)
    if not isinstance(raw, dict):
        _warn(collected, "cv", "object", raw)
        return CV()

    try:
        payload = {
            "identity": _as_identity(raw.get("identity"), "identity", collected),
            "summary": _as_str(raw.get("summary"), "summary", collected),
            "experiences": _as_experiences(
                raw.get("experiences"), "experiences", collected
            ),
            "projects": _as_projects(raw.get("projects"), "projects", collected),
            "education": _as_education(raw.get("education"), "education", collected),
            "skills": _as_str_list(raw.get("skills"), "skills", collected),
            "languages": _as_languages(raw.get("languages"), "languages", collected),
            "certifications": _as_certifications(
                raw.get("certifications"), "certifications", collected
            ),
        }
        return CV.model_validate(payload)
    except Exception:
        # Defensive fallback for an unforeseen Pydantic edge case. No values.
        collected.append("cv: invalid payload, returned empty CV")
        return CV()


__all__ = [
    "SCHEMA_VERSION",
    "CefrLevel",
    "Certification",
    "CV",
    "Education",
    "Experience",
    "ExperienceType",
    "Identity",
    "Language",
    "Link",
    "LinkKind",
    "Project",
    "coerce_cv",
]
