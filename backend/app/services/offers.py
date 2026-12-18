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
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import EducationDegreeMap, Offer, OfferChunk, OfferSkill, Skill
from app.parsers._offer_norm import (
    SkillDictionary,
    canonical_language,
    classify_remote,
    fold,
    language_level,
    normalize_text,
    parse_degree,
    redact_pii,
    seniority_from_years,
    stable_id,
    strip_markdown,
)
from app.parsers.offer_parser import (
    DeterministicOfferParser,
    extract_contract,
    extract_contract_terms,
    refresh_presence,
)
from app.schemas.offer import (
    OFFER_SCHEMA_VERSION,
    OfferFields,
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

MANUAL_PARSER_NAME = "manual"
MANUAL_PARSER_VERSION = "1"
OFFER_STATUSES = ("draft", "published")

_LIST_FIELDS = {
    "responsibilities",
    "benefits",
    "required_skills",
    "preferred_skills",
    "other_skills",
    "unknown_skills",
    "education",
    "languages",
}


class OfferValidationError(ValueError):
    """Structured/manual offer fields did not pass validation."""


class DuplicateOfferError(RuntimeError):
    """An update would collide with another offer's ``text_hash``."""

    def __init__(self, offer_id: uuid.UUID | None = None) -> None:
        super().__init__("Offer content matches another stored offer")
        self.offer_id = offer_id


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


# ---------------------------------------------------------------------------
# Structured/manual offer building
# ---------------------------------------------------------------------------


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "invalid offer fields"


def _clean_items(values: Any) -> list[str]:
    if not values:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        key = fold(text)
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _redact_clean(value: str) -> str:
    if not value:
        return ""
    return redact_pii(normalize_text(value))[0]


def _resolve_manual_skills(
    dictionary: SkillDictionary,
    required: list[str],
    preferred: list[str],
    other: list[str],
    unknown: list[str],
) -> tuple[dict[str, list[str]], list[str]]:
    buckets: dict[str, list[str]] = {
        "required": [],
        "preferred": [],
        "other": [],
    }
    unknown_out = _clean_items(unknown)
    unknown_seen = {fold(item) for item in unknown_out}
    seen_canonical: set[str] = set()
    for kind, names in (
        ("required", required),
        ("preferred", preferred),
        ("other", other),
    ):
        for raw_name in _clean_items(names):
            hits = dictionary.find(raw_name)
            if not hits:
                key = fold(raw_name)
                if key not in unknown_seen:
                    unknown_seen.add(key)
                    unknown_out.append(raw_name)
                continue
            for hit in hits:
                canonical = hit.canonical
                if canonical in seen_canonical:
                    continue
                seen_canonical.add(canonical)
                buckets[kind].append(canonical)
    return buckets, unknown_out


def _normalize_manual_languages(
    items: list[Any],
) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if not isinstance(item, Mapping):
            continue
        language = canonical_language(str(item.get("language") or "").strip())
        if not language:
            continue
        key = fold(language)
        if key in seen:
            continue
        seen.add(key)
        raw_level = str(item.get("level") or "").strip()
        level, source = language_level(raw_level) if raw_level else ("", "")
        if raw_level and not level:
            level = raw_level
            source = "manual"
        requirement = str(item.get("requirement") or "unspecified").strip().lower()
        if requirement not in {"required", "preferred", "excluded", "unspecified"}:
            requirement = "unspecified"
        result.append(
            {
                "language": language,
                "level": level,
                "level_source": source,
                "requirement": requirement,
                "raw": f"{language} {raw_level}".strip(),
            }
        )
    return result


def _normalize_education_level(
    value: str, degree_rows: tuple[tuple[str, str, int], ...]
) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    parsed = parse_degree(raw, degree_rows)
    return parsed.level or raw.lower()


def _manual_seed(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_manual_offer(
    fields: Mapping[str, Any],
    *,
    dictionary: SkillDictionary,
    degree_rows: tuple[tuple[str, str, int], ...],
) -> tuple[Any, Any, str]:
    """Build ``(JobOffer, OfferMeta, text_hash)`` from structured fields."""
    try:
        parsed = OfferFields.model_validate(dict(fields))
    except ValidationError as exc:
        raise OfferValidationError(_format_validation_error(exc)) from exc

    title = parsed.title.strip()
    company = parsed.company.strip()
    location = parsed.location.strip()
    salary = parsed.salary.strip()
    contract_raw = parsed.contract.strip()
    contract = extract_contract(contract_raw) if contract_raw else ""
    if contract_raw and not contract:
        contract = contract_raw.lower()
    contract_terms = extract_contract_terms(contract_raw) if contract_raw else []
    if contract and not contract_terms:
        contract_terms = [contract]

    remote_raw = parsed.remote.strip()
    remote = classify_remote(remote_raw)[0] if remote_raw else ""
    if remote_raw and not remote:
        remote = remote_raw.lower()

    seniority = parsed.seniority.strip().lower()
    min_years = parsed.experience.min_years
    max_years = parsed.experience.max_years

    edu_min = _normalize_education_level(parsed.education_level.min, degree_rows)
    edu_max = _normalize_education_level(parsed.education_level.max, degree_rows)
    if edu_min and not edu_max:
        edu_max = edu_min

    buckets, unknown = _resolve_manual_skills(
        dictionary,
        parsed.required_skills,
        parsed.preferred_skills,
        parsed.other_skills,
        parsed.unknown_skills,
    )
    languages = _normalize_manual_languages(list(parsed.languages))
    responsibilities = _clean_items(
        [_redact_clean(item) for item in parsed.responsibilities]
    )
    benefits = _clean_items([_redact_clean(item) for item in parsed.benefits])
    education = _clean_items(parsed.education)
    description = _redact_clean(parsed.description)
    raw_text = _redact_clean(parsed.raw_text)

    seed_payload = {
        "title": title,
        "company": company,
        "location": location,
        "contract": contract,
        "contract_terms": contract_terms,
        "seniority": seniority,
        "seniority_inferred": seniority_from_years(min_years, max_years),
        "remote": remote,
        "salary": salary,
        "description": description,
        "responsibilities": responsibilities,
        "benefits": benefits,
        "required_skills": buckets["required"],
        "preferred_skills": buckets["preferred"],
        "other_skills": buckets["other"],
        "unknown_skills": unknown,
        "experience": {"min_years": min_years, "max_years": max_years},
        "education": education,
        "education_level": {"min": edu_min, "max": edu_max},
        "languages": languages,
        "raw_text": raw_text,
    }
    seed = _manual_seed(seed_payload)

    raw_offer = {
        "id": stable_id(seed),
        **seed_payload,
        "source": "manual",
        "parser_version": MANUAL_PARSER_VERSION,
        "warnings": [],
        "evidence": {},
    }
    offer = coerce_offer(raw_offer)
    offer_dict = offer.model_dump(mode="json")
    warnings: list[str] = []
    if unknown:
        warnings.append(f"unknown_skills:{len(unknown)}")
    warnings, needs_review = refresh_presence(warnings, offer_dict)
    offer.warnings = warnings

    meta = coerce_offer_meta(
        {
            "parser_name": MANUAL_PARSER_NAME,
            "parser_version": MANUAL_PARSER_VERSION,
            "schema_version": OFFER_SCHEMA_VERSION,
            "warnings": warnings,
            "needs_review": needs_review,
            "sections_found": [],
        }
    )
    return offer, meta, _text_hash(seed)


def _sync_offer_skills(
    session: Session,
    offer_row: Offer,
    offer,
    canonical_to_id: Mapping[str, int],
    parser_version: str,
    *,
    replace: bool = False,
) -> None:
    if replace:
        session.execute(delete(OfferSkill).where(OfferSkill.offer_id == offer_row.id))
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
                    offer_id=offer_row.id,
                    skill_id=skill_id,
                    kind=kind,
                    parser_version=parser_version,
                )
            )


def _store_offer(
    session: Session,
    offer,
    meta,
    text_hash: str,
    canonical_to_id: Mapping[str, int],
    *,
    parser_name: str,
    parser_version: str,
    status: str,
    embed: bool,
    encoder: object | None,
) -> OfferOutcome:
    existing = get_offer_by_hash(session, text_hash)
    if existing is not None:
        logger.info(
            "offer_duplicate_skipped hash=%s offer_id=%s",
            text_hash[:12],
            existing.id,
        )
        if embed and existing.status == "published":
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
        parser_name=parser_name,
        parser_version=parser_version,
        schema_version=OFFER_SCHEMA_VERSION,
        status=status,
    )
    session.add(row)
    session.flush()
    _sync_offer_skills(
        session, row, offer, canonical_to_id, parser_version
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
        logger.info(
            "offer_duplicate_race_skipped hash=%s offer_id=%s",
            text_hash[:12],
            existing.id,
        )
        if embed and existing.status == "published":
            _embed_offer_units(session, existing, encoder=encoder)
        return OfferOutcome(existing, duplicate=True)

    # The offer is durable: embedding runs on its own transaction, exactly like
    # the document path, so a missing model can never lose the offer.
    if embed and row.status == "published":
        _embed_offer_units(session, row, encoder=encoder)

    logger.info(
        "offer_created offer_id=%s parser=%s status=%s required_skills=%d review_items=%d",
        row.id,
        parser_name,
        status,
        len(offer.required_skills),
        len(meta.needs_review),
    )
    return OfferOutcome(row, duplicate=False)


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
        if embed and existing.status == "published":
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

    return _store_offer(
        session,
        offer,
        meta,
        _text_hash(offer.raw_text),
        canonical_to_id,
        parser_name=parser.name,
        parser_version=parser.version,
        status="published",
        embed=embed,
        encoder=encoder,
    )


def create_manual_offer(
    session: Session,
    fields: Mapping[str, Any],
    *,
    status: str = "published",
    embed: bool = False,
    encoder: object | None = None,
) -> OfferOutcome:
    """Create an offer from structured fields (manual UI or an agent draft)."""
    if status not in OFFER_STATUSES:
        raise OfferValidationError(f"status must be one of {', '.join(OFFER_STATUSES)}")
    dictionary, canonical_to_id = load_skill_dictionary(session)
    degree_rows = load_degree_rows(session)
    offer, meta, text_hash = build_manual_offer(
        fields, dictionary=dictionary, degree_rows=degree_rows
    )
    return _store_offer(
        session,
        offer,
        meta,
        text_hash,
        canonical_to_id,
        parser_name=MANUAL_PARSER_NAME,
        parser_version=MANUAL_PARSER_VERSION,
        status=status,
        embed=embed,
        encoder=encoder,
    )


def _existing_offer_fields(offer: Offer) -> dict[str, Any]:
    data = offer.offer or {}
    experience = data.get("experience") if isinstance(data.get("experience"), dict) else {}
    education_level = (
        data.get("education_level")
        if isinstance(data.get("education_level"), dict)
        else {}
    )
    languages = []
    for item in data.get("languages") or []:
        if not isinstance(item, Mapping):
            continue
        requirement = str(item.get("requirement") or "unspecified")
        if requirement not in {"required", "preferred", "excluded", "unspecified"}:
            requirement = "unspecified"
        languages.append(
            {
                "language": str(item.get("language") or ""),
                "level": str(item.get("level") or ""),
                "requirement": requirement,
            }
        )
    min_years = offer.min_years
    if min_years is None:
        min_years = experience.get("min_years")
    max_years = offer.max_years
    if max_years is None:
        max_years = experience.get("max_years")
    return {
        "title": offer.title or str(data.get("title") or ""),
        "company": offer.company or str(data.get("company") or ""),
        "location": offer.location or str(data.get("location") or ""),
        "contract": offer.contract or str(data.get("contract") or ""),
        "remote": str(data.get("remote") or ""),
        "salary": str(data.get("salary") or ""),
        "seniority": str(data.get("seniority") or ""),
        "description": str(data.get("description") or ""),
        "responsibilities": list(data.get("responsibilities") or []),
        "benefits": list(data.get("benefits") or []),
        "required_skills": list(data.get("required_skills") or []),
        "preferred_skills": list(data.get("preferred_skills") or []),
        "other_skills": list(data.get("other_skills") or []),
        "unknown_skills": list(data.get("unknown_skills") or []),
        "experience": {"min_years": min_years, "max_years": max_years},
        "education": list(data.get("education") or []),
        "education_level": {
            "min": offer.education_level_min
            or str(education_level.get("min") or ""),
            "max": offer.education_level_max
            or str(education_level.get("max") or ""),
        },
        "languages": languages,
        "raw_text": offer.raw_text or str(data.get("raw_text") or ""),
    }


def _merge_offer_fields(
    existing: Mapping[str, Any], patch: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(existing)
    for key, value in patch.items():
        if key in {"experience", "education_level"}:
            base = dict(merged.get(key) or {})
            if value is None:
                merged[key] = {}
            elif isinstance(value, Mapping):
                base.update(value)
                merged[key] = base
        elif value is None:
            merged[key] = [] if key in _LIST_FIELDS else ""
        else:
            merged[key] = value
    return merged


def update_offer(
    session: Session,
    offer: Offer,
    *,
    fields: Mapping[str, Any] | None = None,
    status: str | None = None,
    embed: bool = False,
    encoder: object | None = None,
) -> OfferOutcome:
    """Edit structured fields and/or publication status; commit and embed."""
    if status is not None and status not in OFFER_STATUSES:
        raise OfferValidationError(f"status must be one of {', '.join(OFFER_STATUSES)}")
    old_status = offer.status
    fields_changed = fields is not None
    if fields is not None:
        merged = _merge_offer_fields(_existing_offer_fields(offer), fields)
        dictionary, canonical_to_id = load_skill_dictionary(session)
        degree_rows = load_degree_rows(session)
        new_offer, meta, text_hash = build_manual_offer(
            merged, dictionary=dictionary, degree_rows=degree_rows
        )
        existing = get_offer_by_hash(session, text_hash)
        if existing is not None and existing.id != offer.id:
            raise DuplicateOfferError(existing.id)
        offer.text_hash = text_hash
        offer.title = new_offer.title
        offer.company = new_offer.company
        offer.contract = new_offer.contract
        offer.location = new_offer.location
        offer.min_years = new_offer.experience.min_years
        offer.max_years = new_offer.experience.max_years
        offer.education_level_min = new_offer.education_level.min
        offer.education_level_max = new_offer.education_level.max
        offer.raw_text = new_offer.raw_text
        offer.offer = new_offer.to_dict()
        offer.meta = meta.model_dump(mode="json")
        offer.parser_name = MANUAL_PARSER_NAME
        offer.parser_version = MANUAL_PARSER_VERSION
        offer.schema_version = OFFER_SCHEMA_VERSION
        _sync_offer_skills(
            session,
            offer,
            new_offer,
            canonical_to_id,
            MANUAL_PARSER_VERSION,
            replace=True,
        )
        sync_offer_chunks(session, offer)

    if status is not None:
        offer.status = status

    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        existing = get_offer_by_hash(session, offer.text_hash) if fields_changed else None
        raise DuplicateOfferError(existing.id if existing else None) from exc

    if (
        embed
        and offer.status == "published"
        and (fields_changed or old_status != "published")
    ):
        _embed_offer_units(session, offer, encoder=encoder)

    logger.info(
        "offer_updated offer_id=%s status=%s fields_changed=%s",
        offer.id,
        offer.status,
        fields_changed,
    )
    return OfferOutcome(offer, duplicate=False)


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
    session: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    status: str | None = None,
) -> tuple[list[Offer], int]:
    """Newest offers first, with the total count for pagination."""
    if status is not None and status not in OFFER_STATUSES:
        raise OfferValidationError(
            f"status must be one of {', '.join(OFFER_STATUSES)}"
        )
    count_query = select(func.count()).select_from(Offer)
    rows_query = select(Offer)
    if status is not None:
        count_query = count_query.where(Offer.status == status)
        rows_query = rows_query.where(Offer.status == status)
    total = session.execute(count_query).scalar_one()
    rows = (
        session.execute(
            rows_query.order_by(Offer.created_at.desc()).offset(offset).limit(limit)
        )
        .scalars()
        .all()
    )
    return list(rows), int(total)
