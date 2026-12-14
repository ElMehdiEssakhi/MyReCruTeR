"""Offer ingestion: raw text -> deterministic parse -> ``offers`` rows.

Dictionaries come from the database (``skills`` and
``education_degree_map``, seeded by migration 0003), so offer skills use
the exact canonical names/links as candidate profiles. The parse itself
is offline and reproducible (``app.parsers.offer_parser``); unknown
skills stay visible in the JSON and simply get no ``offer_skills`` row.
Reposting the same ad returns the existing row (``duplicate=True``),
mirroring document ingestion.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import EducationDegreeMap, Offer, OfferSkill, Skill
from app.parsers._offer_norm import (
    SkillDictionary,
    fold,
    normalize_text,
    redact_pii,
    strip_markdown,
)
from app.parsers.offer_parser import DeterministicOfferParser
from app.schemas.offer import (
    OFFER_SCHEMA_VERSION,
    coerce_offer,
    coerce_offer_meta,
)

logger = logging.getLogger(__name__)


@dataclass
class OfferOutcome:
    offer: Offer
    duplicate: bool = False


def load_skill_dictionary(
    session: Session,
) -> tuple[SkillDictionary, dict[str, int]]:
    """Build the parser dictionary from the ``skills`` table."""
    rows = session.execute(select(Skill)).scalars().all()
    entries = [
        {"canonical": row.canonical, "aliases": list(row.aliases or [])}
        for row in rows
    ]
    return SkillDictionary(entries), {row.canonical: row.id for row in rows}


def load_degree_rows(
    session: Session,
) -> tuple[tuple[str, str, int], ...]:
    """Degree alias rows as ``(folded_phrase, level, priority)`` triples."""
    rows = session.execute(select(EducationDegreeMap)).scalars().all()
    triples = [
        (fold(row.alias), row.degree_level, int(row.priority)) for row in rows
    ]
    return tuple(sorted(triples, key=lambda row: row[2], reverse=True))


def _text_hash(raw_text: str) -> str:
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def get_offer_by_hash(session: Session, text_hash: str) -> Offer | None:
    return session.execute(
        select(Offer).where(Offer.text_hash == text_hash)
    ).scalar_one_or_none()


def create_offer(
    session: Session, text: str, parser: object | None = None
) -> OfferOutcome:
    """Parse ``text`` and store the offer (or return the existing row)."""
    # Cheap dedup before parsing: with the hybrid parser a repost would
    # otherwise pay for a full LLM call just to be discarded.
    clean_text, _ = redact_pii(strip_markdown(normalize_text(text)))
    existing = get_offer_by_hash(session, _text_hash(clean_text))
    if existing is not None:
        logger.info("offer_duplicate_skipped hash=%s offer_id=%s", _text_hash(clean_text)[:12], existing.id)
        return OfferOutcome(existing, duplicate=True)

    dictionary, canonical_to_id = load_skill_dictionary(session)
    degree_rows = load_degree_rows(session)
    parser = parser or DeterministicOfferParser()  # type: ignore[assignment]

    result = parser.parse(text, dictionary=dictionary, degree_rows=degree_rows)

    coercion_warnings: list[str] = []
    offer = coerce_offer(result.get("offer"), coercion_warnings)
    meta = coerce_offer_meta(result.get("meta"), coercion_warnings)

    # Parser identity always wins; this is what gets stored.
    meta.parser_name = parser.name
    meta.parser_version = parser.version
    meta.schema_version = OFFER_SCHEMA_VERSION
    offer.parser_version = parser.version
    if coercion_warnings:
        meta.warnings = list(
            dict.fromkeys([*meta.warnings, *coercion_warnings])
        )
        if "offer" not in meta.needs_review:
            meta.needs_review.append("offer")

    text_hash = _text_hash(offer.raw_text)
    existing = get_offer_by_hash(session, text_hash)
    if existing is not None:
        logger.info("offer_duplicate_skipped hash=%s offer_id=%s", text_hash[:12], existing.id)
        return OfferOutcome(existing, duplicate=True)

    row = Offer(
        text_hash=text_hash,
        title=offer.title,
        company=offer.company,
        contract=offer.contract,
        location=offer.location,
        min_years=offer.experience.min_years,
        max_years=offer.experience.max_years,
        education_level_min=offer.education_level.min,
        education_level_max=offer.education_level.max,
        raw_text=offer.raw_text,
        offer=offer.to_dict(),
        meta=meta.model_dump(mode="json"),
        parser_name=parser.name,
        parser_version=parser.version,
        schema_version=OFFER_SCHEMA_VERSION,
    )
    session.add(row)
    session.flush()

    seen: set[int] = set()
    for kind, names in (
        ("required", offer.required_skills),
        ("preferred", offer.preferred_skills),
        ("other", offer.other_skills),
    ):
        for name in names:
            skill_id = canonical_to_id.get(name)
            if skill_id is None or skill_id in seen:
                continue
            seen.add(skill_id)
            session.add(
                OfferSkill(
                    offer_id=row.id,
                    skill_id=skill_id,
                    kind=kind,
                    parser_version=parser.version,
                )
            )

    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = get_offer_by_hash(session, text_hash)
        if existing is None:
            raise
        logger.info("offer_duplicate_race_skipped hash=%s offer_id=%s", text_hash[:12], existing.id)
        return OfferOutcome(existing, duplicate=True)

    logger.info(
        "offer_created offer_id=%s parser=%s required_skills=%d review_items=%d",
        row.id,
        parser.name,
        len(offer.required_skills),
        len(meta.needs_review),
    )
    return OfferOutcome(row, duplicate=False)


def get_offer(session: Session, offer_id: uuid.UUID) -> Offer | None:
    return session.get(Offer, offer_id)


def list_offers(
    session: Session, *, limit: int = 20, offset: int = 0
) -> tuple[list[Offer], int]:
    """Newest offers first, with the total count for pagination."""
    total = session.execute(select(func.count()).select_from(Offer)).scalar_one()
    rows = (
        session.execute(
            select(Offer)
            .order_by(Offer.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return list(rows), int(total)
