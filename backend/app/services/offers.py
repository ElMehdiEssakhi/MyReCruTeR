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

from app.models import EducationDegreeMap, Offer, OfferChunk, OfferSkill, Skill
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
from app.services.embeddings import (
    EmbeddingError,
    EmbeddingStats,
    embed_offer_chunks,
)
from app.services.semantic import offer_requirements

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


# ---------------------------------------------------------------------------
# Offer requirement units (the query side of semantic matching)
# ---------------------------------------------------------------------------


def offer_chunk_specs(offer: Offer) -> list[tuple[str, str, str]]:
    """Return ``(kind, source_ref, text)`` for every embeddable offer unit.

    The definition lives in ``services.semantic.offer_requirements`` so the
    rows, the matcher and the offline evaluation all see the same units.
    Required/preferred skills are deliberately absent: they are matched
    exactly through ``offer_skills``, never by vector similarity.
    """
    requirements = offer_requirements(
        {
            "title": offer.title,
            "description": (offer.offer or {}).get("description") or "",
            "responsibilities": (offer.offer or {}).get("responsibilities") or [],
        }
    )
    return [
        (requirement.kind, requirement.source_ref, requirement.text)
        for requirement in requirements
    ]


@dataclass
class OfferChunkStats:
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0


def sync_offer_chunks(session: Session, offer: Offer) -> OfferChunkStats:
    """Make ``offer_chunks`` match the offer, re-embedding only what changed.

    Units are diffed by ``(kind, source_ref)`` and compared on ``text_hash``:
    a row whose text is unchanged keeps its vector, a changed row is cleared
    (``embedding``/``model_name``/``embedded_at`` NULL) so the next embed job
    picks it up, and rows that no longer exist are deleted. Caller commits.
    """
    stats = OfferChunkStats()
    existing = {
        (chunk.kind, chunk.source_ref): chunk
        for chunk in session.scalars(
            select(OfferChunk).where(OfferChunk.offer_id == offer.id)
        )
    }

    for kind, source_ref, text in offer_chunk_specs(offer):
        digest = _text_hash(text)
        chunk = existing.pop((kind, source_ref), None)
        if chunk is None:
            session.add(
                OfferChunk(
                    offer_id=offer.id,
                    kind=kind,
                    source_ref=source_ref,
                    text=text,
                    text_hash=digest,
                )
            )
            stats.created += 1
        elif chunk.text_hash != digest or chunk.text != text:
            chunk.text = text
            chunk.text_hash = digest
            chunk.embedding = None
            chunk.model_name = None
            chunk.embedded_at = None
            stats.updated += 1
        else:
            stats.unchanged += 1

    for stale in existing.values():
        session.delete(stale)
        stats.deleted += 1

    session.flush()
    return stats


def create_offer(
    session: Session,
    text: str,
    parser: object | None = None,
    *,
    embed: bool = False,
    encoder: object | None = None,
) -> OfferOutcome:
    """Parse ``text`` and store the offer (or return the existing row).

    ``embed`` fills the requirement units' vectors in the same call, on its own
    transaction after the offer is durable (see :func:`_embed_offer_units`).
    Callers wire it to ``settings.embed_after_parse`` so one switch controls
    every inline embedding.
    """
    # Cheap dedup before parsing: with the hybrid parser a repost would
    # otherwise pay for a full LLM call just to be discarded.
    clean_text, _ = redact_pii(strip_markdown(normalize_text(text)))
    existing = get_offer_by_hash(session, _text_hash(clean_text))
    if existing is not None:
        logger.info("offer_duplicate_skipped hash=%s offer_id=%s", _text_hash(clean_text)[:12], existing.id)
        # A repost is the natural retry when the model was unavailable the
        # first time: embed only units that still have no vector.
        if embed:
            _embed_offer_units(session, existing, encoder=encoder)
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
        if embed:
            _embed_offer_units(session, existing, encoder=encoder)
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

    # Requirement units for semantic matching. The text is written here; the
    # vectors are filled below (inline, best effort) or later by
    # ``app.cli embed --offers``.
    sync_offer_chunks(session, row)

    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = get_offer_by_hash(session, text_hash)
        if existing is None:
            raise
        logger.info("offer_duplicate_race_skipped hash=%s offer_id=%s", text_hash[:12], existing.id)
        return OfferOutcome(existing, duplicate=True)

    # The offer is durable: embedding runs on its own transaction, exactly like
    # the document path, so a missing model can never lose the offer.
    if embed:
        _embed_offer_units(session, row, encoder=encoder)

    logger.info(
        "offer_created offer_id=%s parser=%s required_skills=%d review_items=%d",
        row.id,
        parser.name,
        len(offer.required_skills),
        len(meta.needs_review),
    )
    return OfferOutcome(row, duplicate=False)


def _embed_offer_units(
    session: Session, offer: Offer, *, encoder: object | None = None
) -> EmbeddingStats | None:
    """Embed one offer's requirement units; never raises for the model.

    Called after the offer is committed, on its own transaction (same rule as
    the document path): a missing or broken model leaves the units without a
    vector. The matcher then reports ``offer_chunks_not_synced`` and returns
    matching-1.1 scores, and ``app.cli embed --offers`` fills them later.
    Nothing is encoded when every unit already carries a current vector, so a
    repost does not load the model.
    """
    offer_id = offer.id
    try:
        stats = embed_offer_chunks(session, offer_id=offer_id, encoder=encoder)
        session.commit()
    except EmbeddingError as exc:
        session.rollback()
        logger.warning(
            "offer_embedding_unavailable offer_id=%s class=%s",
            offer_id,
            type(exc).__name__,
        )
        return None
    except Exception as exc:  # never lose a good offer over the embed step
        session.rollback()
        logger.exception(
            "offer_embedding_failed offer_id=%s class=%s",
            offer_id,
            type(exc).__name__,
        )
        return None
    logger.info(
        "offer_embedded offer_id=%s embedded=%d skipped=%d",
        offer_id,
        stats.embedded,
        stats.skipped,
    )
    return stats


def get_offer(session: Session, offer_id: uuid.UUID) -> Offer | None:
    return session.get(Offer, offer_id)


def delete_offer(session: Session, offer: Offer) -> None:
    """Delete an offer and commit.

    ``offer_skills`` and ``offer_chunks`` (with their vectors) hang off the
    offer row and are removed by the cascade, so no other table needs a pass.
    """
    offer_id = offer.id
    session.delete(offer)
    session.commit()
    logger.info("offer_deleted offer_id=%s", offer_id)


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
