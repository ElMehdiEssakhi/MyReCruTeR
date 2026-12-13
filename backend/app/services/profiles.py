"""Read-side queries over the derived profile tables.

Filters run in SQL first. An optional free-text ``q`` only reorders the already
filtered set by chunk-vector distance; chunks without an embedding (the normal
case until the separate embedding job runs) are skipped and the result keeps the
filters-only order.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models import (
    Chunk,
    Document,
    Profile,
    ProfileEducation,
    ProfileExperience,
    ProfileLanguage,
    ProfileSkill,
    Skill,
)
from app.services.embeddings import EMBEDDING_MODEL
from app.services.normalize import (
    country_to_iso,
    language_iso,
    normalize_key,
    normalize_text,
)

logger = logging.getLogger(__name__)

CEFR_RANK = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

_query_embedder = None


def _query_vector(text: str) -> list[float] | None:
    """Lazy query embedding. Any failure just disables ranking for this call."""
    global _query_embedder
    try:
        from sentence_transformers import SentenceTransformer

        if _query_embedder is None:
            _query_embedder = SentenceTransformer(EMBEDDING_MODEL)
        vector = _query_embedder.encode(text, normalize_embeddings=True)
        return [float(value) for value in vector]
    except Exception:
        logger.warning("query_embedding_unavailable model=%s", EMBEDDING_MODEL)
        return None


def _resolve_skill_ids(session: Session, values: list[str]) -> list[int] | None:
    """Map canonical names and aliases to ids. ``None`` means unknown input."""
    rows = session.execute(select(Skill.id, Skill.canonical, Skill.aliases)).all()
    lookup: dict[str, int] = {}
    for row in rows:
        lookup.setdefault(normalize_key(row.canonical), row.id)
        for alias in row.aliases or []:
            lookup.setdefault(normalize_key(alias), row.id)

    resolved: set[int] = set()
    for value in values:
        key = normalize_key(value)
        if not key:
            continue
        skill_id = lookup.get(key)
        if skill_id is None:
            return None
        resolved.add(skill_id)
    return sorted(resolved)


def _cefr_at_least(level: str) -> list[str]:
    rank = CEFR_RANK.get(level.upper(), 0)
    return [code for code, value in CEFR_RANK.items() if value >= rank]


def search_profiles(
    session: Session,
    *,
    country: str | None = None,
    city: str | None = None,
    min_exp_months: int | None = None,
    kind: str | None = None,
    skills: list[str] | None = None,
    skills_mode: str = "any",
    degree_level: str | None = None,
    language: str | None = None,
    min_cefr: str | None = None,
    query: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    conditions: list[Any] = [Document.deleted_at.is_(None)]

    def _empty() -> dict[str, Any]:
        return {"items": [], "total": 0, "page": page, "page_size": page_size}

    if country and country.strip():
        value = country_to_iso(country) or country.strip().upper()
        conditions.append(Profile.country_iso == value)

    if city and city.strip():
        conditions.append(Profile.city_norm == normalize_text(city))

    if min_exp_months is not None:
        conditions.append(Profile.exp_months_total >= min_exp_months)

    if kind:
        conditions.append(
            select(ProfileExperience.parse_id)
            .where(
                ProfileExperience.parse_id == Profile.parse_id,
                ProfileExperience.kind == kind,
            )
            .exists()
        )

    skill_values = [item for item in (skills or []) if item and item.strip()]
    if skill_values:
        skill_ids = _resolve_skill_ids(session, skill_values)
        if skill_ids is None:
            return _empty()
        if not skill_ids:
            return _empty()
        if skills_mode == "all":
            matched = (
                select(func.count(func.distinct(ProfileSkill.skill_id)))
                .where(
                    ProfileSkill.parse_id == Profile.parse_id,
                    ProfileSkill.skill_id.in_(skill_ids),
                )
                .scalar_subquery()
            )
            conditions.append(matched == len(skill_ids))
        else:
            conditions.append(
                select(ProfileSkill.parse_id)
                .where(
                    ProfileSkill.parse_id == Profile.parse_id,
                    ProfileSkill.skill_id.in_(skill_ids),
                )
                .exists()
            )

    if degree_level:
        conditions.append(
            select(ProfileEducation.parse_id)
            .where(
                ProfileEducation.parse_id == Profile.parse_id,
                ProfileEducation.degree_level == degree_level,
            )
            .exists()
        )

    if language or min_cefr:
        lang_conditions = [ProfileLanguage.parse_id == Profile.parse_id]
        if language:
            iso = language_iso(language)
            if iso is None:
                return _empty()
            lang_conditions.append(ProfileLanguage.lang_iso == iso)
        if min_cefr:
            lang_conditions.append(
                ProfileLanguage.cefr.in_(_cefr_at_least(min_cefr))
            )
        conditions.append(select(ProfileLanguage.parse_id).where(*lang_conditions).exists())

    base = (
        select(Profile.parse_id)
        .join(Document, Document.id == Profile.document_id)
        .where(*conditions)
    )
    total = int(
        session.scalar(select(func.count()).select_from(base.subquery())) or 0
    )

    ranked = None
    q = (query or "").strip()
    if q:
        has_vectors = session.scalar(
            select(Chunk.id)
            .join(Profile, Profile.parse_id == Chunk.parse_id)
            .join(Document, Document.id == Profile.document_id)
            .where(*conditions, Chunk.embedding.is_not(None))
            .limit(1)
        )
        vector = _query_vector(q) if has_vectors is not None else None
        if vector is not None:
            ranked = (
                select(
                    Chunk.parse_id.label("parse_id"),
                    func.min(Chunk.embedding.cosine_distance(vector)).label("distance"),
                )
                .where(Chunk.embedding.is_not(None))
                .group_by(Chunk.parse_id)
                .subquery()
            )

    # The conditions above reference ``Document.deleted_at``, so the statement
    # needs the same join as ``base``; without it PostgreSQL cross-joins every
    # document and each profile shows up once per non-deleted document.
    statement = select(Profile).join(
        Document, Document.id == Profile.document_id
    )
    if ranked is not None:
        statement = statement.outerjoin(
            ranked, ranked.c.parse_id == Profile.parse_id
        ).add_columns(ranked.c.distance)
        order_by = [
            ranked.c.distance.asc().nulls_last(),
            Profile.last_end_date.desc().nulls_last(),
            Profile.parse_id,
        ]
    else:
        order_by = [
            Profile.last_end_date.desc().nulls_last(),
            Profile.parse_id,
        ]

    offset = (page - 1) * page_size
    rows = session.execute(
        statement.where(*conditions).order_by(*order_by).limit(page_size).offset(offset)
    ).all()

    profiles = [row[0] for row in rows]
    ids = [profile.parse_id for profile in profiles]
    skills_by_parse: dict[Any, list[str]] = {}
    languages_by_parse: dict[Any, list[dict[str, Any]]] = {}
    degrees_by_parse: dict[Any, list[str]] = {}

    if ids:
        for parse_id, canonical in session.execute(
            select(ProfileSkill.parse_id, Skill.canonical)
            .join(Skill, Skill.id == ProfileSkill.skill_id)
            .where(ProfileSkill.parse_id.in_(ids))
            .order_by(Skill.canonical)
        ).all():
            skills_by_parse.setdefault(parse_id, []).append(canonical)

        for row in session.execute(
            select(
                ProfileLanguage.parse_id,
                ProfileLanguage.lang_iso,
                ProfileLanguage.cefr,
                ProfileLanguage.level_raw,
            )
            .where(ProfileLanguage.parse_id.in_(ids))
            .order_by(ProfileLanguage.parse_id, ProfileLanguage.position)
        ).all():
            languages_by_parse.setdefault(row.parse_id, []).append(
                {
                    "lang_iso": row.lang_iso,
                    "cefr": row.cefr,
                    "level_raw": row.level_raw,
                }
            )

        for parse_id, level in session.execute(
            select(ProfileEducation.parse_id, ProfileEducation.degree_level)
            .where(ProfileEducation.parse_id.in_(ids))
            .distinct()
        ).all():
            degrees_by_parse.setdefault(parse_id, []).append(level)

    items = []
    for index, profile in enumerate(profiles):
        distance = None
        if ranked is not None:
            distance = rows[index][1]
        items.append(
            {
                "document_id": str(profile.document_id),
                "parse_id": str(profile.parse_id),
                "full_name": profile.full_name,
                "email": profile.email,
                "phone_e164": profile.phone_e164,
                "city": profile.city_norm,
                "country_iso": profile.country_iso,
                "country_inferred": profile.country_inferred,
                "linkedin_url": profile.linkedin_url,
                "github_url": profile.github_url,
                "exp_months_total": profile.exp_months_total,
                "exp_months_internship": profile.exp_months_internship,
                "exp_months_fulltime": profile.exp_months_fulltime,
                "last_end_date": (
                    profile.last_end_date.isoformat()
                    if profile.last_end_date
                    else None
                ),
                "availability_date": (
                    profile.availability_date.isoformat()
                    if profile.availability_date
                    else None
                ),
                "is_currently_employed": profile.is_currently_employed,
                "gap_months_max": profile.gap_months_max,
                "gaps": profile.gaps,
                "quality": profile.quality,
                "skills": skills_by_parse.get(profile.parse_id, []),
                "languages": languages_by_parse.get(profile.parse_id, []),
                "degree_levels": sorted(degrees_by_parse.get(profile.parse_id, [])),
                "distance": float(distance) if distance is not None else None,
            }
        )

    return {"items": items, "total": total, "page": page, "page_size": page_size}


def find_duplicates(session: Session, document_id: Any) -> dict[str, Any]:
    """Other documents sharing the email or the phone of this document."""
    target = session.scalar(
        select(Profile).where(Profile.document_id == document_id)
    )
    if target is None:
        return {"items": []}

    conditions = []
    if target.email:
        conditions.append(Profile.email == target.email)
    if target.phone_e164:
        conditions.append(Profile.phone_e164 == target.phone_e164)
    if not conditions:
        return {"items": []}

    rows = session.execute(
        select(Profile, Document)
        .join(Document, Document.id == Profile.document_id)
        .where(
            Profile.document_id != document_id,
            Document.deleted_at.is_(None),
            or_(*conditions),
        )
        .order_by(Document.received_at.desc(), Profile.parse_id)
    ).all()

    items = []
    for profile, document in rows:
        matched = []
        if target.email and profile.email == target.email:
            matched.append("email")
        if target.phone_e164 and profile.phone_e164 == target.phone_e164:
            matched.append("phone")
        items.append(
            {
                "document_id": str(profile.document_id),
                "original_filename": document.original_filename,
                "status": document.status,
                "received_at": (
                    document.received_at.isoformat()
                    if document.received_at
                    else None
                ),
                "matched_on": matched,
            }
        )
    return {"items": items}


__all__ = ["EMBEDDING_MODEL", "find_duplicates", "search_profiles"]
