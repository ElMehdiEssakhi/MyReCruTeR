"""Deterministic offer-to-candidate matching.

Scores every current profile against one parsed offer using the shared
canonical ``skills`` table (``offer_skills`` on the offer side,
``profile_skills`` on the candidate side), then languages, experience and
education. The result is computed on read and nothing is persisted:
ranking is cheap at this scale, and a stored score would go stale the
moment an offer is reparsed.

Weights renormalise over the components the offer actually specifies, so
an offer without preferred skills is not capped below 100. Unknown offer
skills have no ``skill_id`` and cannot be matched; they are reported as
``unscored_unknown_skills`` instead of being silently dropped, with
display-only ``unknown_hints`` when a candidate's uncanonicalised raw
skills look related. ``other`` skills (mentioned only in
duties/description) are shown in the breakdown but never scored.

Matching 1.1 adds a CV-text evidence fallback: a required/preferred
skill absent from ``profile_skills`` but present (canonical or alias) in
the candidate's extracted text still counts toward coverage, labelled
``*_matched_via_text`` in the breakdown. Loading every candidate text
per request is fine at dev scale; a tsvector prefilter is the scaling
path.

Matching 2.0 adds one semantic component on top of 1.1: the offer's own
free-text requirement units (title, description sentences, duties) are
compared to the candidate's evidence chunks (summary, experience block, and
one chunk per bullet), and the mean of the top-k cosines is calibrated to
[0, 1] in ``services.semantic``. It is a *soft* signal: exact skill
coverage, languages, years and education keep their formulas and their
share, and a missing required skill still only lowers the score.

The component is all-or-nothing per response. If any candidate in the scored
set (or the offer) does not carry current-model embeddings, the whole
response falls back to 1.1 with ``scoring_version = "matching-1.1"``:
mixing 1.1-style and 2.0-style components inside one ranking would make the
scores incomparable. Semantic scoring is also disabled when the offer has no
free-text requirements at all, which is the one case where 2.0 is 1.1.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    Chunk,
    Document,
    Offer,
    OfferChunk,
    OfferSkill,
    Parse,
    Profile,
    ProfileEducation,
    ProfileLanguage,
    ProfileSkill,
    Skill,
    SkillReview,
    TextExtraction,
)
from app.parsers._offer_norm import _degree_rank, fold
from app.services import semantic
from app.services.embeddings import EMBEDDING_MODEL
from app.services.normalize import cefr_level, language_iso

logger = logging.getLogger(__name__)

SCORING_VERSION = "matching-2.0"
FALLBACK_SCORING_VERSION = "matching-1.1"

# Component weights; present components renormalise to this total.
_WEIGHT_REQUIRED = 0.60
_WEIGHT_PREFERRED = 0.15
_WEIGHT_LANGUAGES = 0.15
_WEIGHT_EXPERIENCE = 0.05
_WEIGHT_EDUCATION = 0.05
# matching-2.0: the 1.1 weights are unchanged, but the total becomes 1.20,
# so the shares renormalise: required skills 60% -> 50% (0.60/1.20),
# preferred 12.5%, languages 12.5%, experience/education 4.2% each. Falling
# back to 1.1 restores the exact 1.1 shares because the component is absent.
_WEIGHT_SEMANTIC = 0.20

# Chunk kinds used as evidence. ``skills`` is a bag of canonical names and
# ``education`` is already scored structurally: both would add noise.
_EVIDENCE_KINDS = ("summary", "experience", "bullet")
_SNIPPET_CHARS = 400

CEFR_RANK = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}


def _cefr_of(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    if text in CEFR_RANK:
        return text
    return cefr_level(text)


def _offer_languages(offer: Offer) -> list[dict[str, Any]]:
    raw = (offer.offer or {}).get("languages") or []
    languages: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("language") or "").strip()
        if not name:
            continue
        languages.append(
            {
                "language": name,
                "lang_iso": language_iso(name),
                "requirement": str(item.get("requirement") or "unspecified"),
                "level_required": _cefr_of(item.get("level")),
            }
        )
    return languages


def _language_credit(
    required_level: str | None, candidate_level: str | None, present: bool
) -> tuple[float | None, bool | None]:
    """(credit, met) for one required language; presence alone counts
    fully when either side has no recorded CEFR level."""
    if not present:
        return 0.0, False
    if required_level is None or candidate_level is None:
        return 1.0, True
    candidate_rank = CEFR_RANK[candidate_level]
    required_rank = CEFR_RANK[required_level]
    if candidate_rank >= required_rank:
        return 1.0, True
    if candidate_rank == required_rank - 1:
        return 0.5, False
    return 0.0, False


def _text_pattern(canonical: str, aliases: Any) -> re.Pattern[str] | None:
    """Word-boundary pattern over folded canonical + aliases (text fallback).

    Forms shorter than 3 folded chars are skipped: in prose they match
    everything (``c`` in "C++" aside, the profile link still canonicalises
    them).
    """
    forms = {
        folded
        for folded in (
            fold(canonical),
            *(fold(str(alias)) for alias in (aliases or [])),
        )
        if len(folded) >= 3
    }
    if not forms:
        return None
    joined = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    return re.compile(r"(?<![a-z0-9])(" + joined + r")(?![a-z0-9])")


def _distinctive_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", fold(text))
        if len(token) >= 4
    }


def _snippet(text: str, limit: int = _SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


@dataclass
class _SemanticState:
    """Result of the 2.0 readiness check and, if ready, the scores."""

    ready: bool
    reason: str
    requirements: tuple[semantic.Requirement, ...] = ()
    chunks: tuple[Chunk, ...] = ()
    matches: dict[str, list[semantic.RequirementMatch]] = field(
        default_factory=dict
    )


def _chunk_counts(
    session: Session, parse_ids: Sequence[uuid.UUID]
) -> tuple[dict[uuid.UUID, int], dict[uuid.UUID, int]]:
    """``(total, current-model)`` chunk counts per parse."""
    totals = {parse_id: 0 for parse_id in parse_ids}
    current = {parse_id: 0 for parse_id in parse_ids}
    if not parse_ids:
        return totals, current
    rows = session.execute(
        select(
            Chunk.parse_id,
            Chunk.model_name,
            Chunk.embedding.is_not(None),
            func.count(),
        )
        .where(Chunk.parse_id.in_(list(parse_ids)))
        .group_by(
            Chunk.parse_id, Chunk.model_name, Chunk.embedding.is_not(None)
        )
    ).all()
    for parse_id, model_name, has_vector, count in rows:
        totals[parse_id] = totals.get(parse_id, 0) + count
        if model_name == EMBEDDING_MODEL and has_vector:
            current[parse_id] = current.get(parse_id, 0) + count
    return totals, current


def _load_semantic_state(
    session: Session, offer: Offer, parse_ids: Sequence[uuid.UUID]
) -> _SemanticState:
    """Load requirement/evidence vectors and score them, or explain why not.

    The gate is deliberately strict: every candidate chunk and every offer
    unit must carry a vector from the *current* model. A single stale row
    would give that candidate a component the others do not have, and the
    scores would no longer be comparable - so the whole response falls back
    instead. That makes a complete ``python -m app.cli embed --force`` (plus
    ``embed --offers``) the prerequisite for turning matching-2.0 on.
    """
    requirements = semantic.offer_requirements(
        {
            "title": offer.title,
            "description": (offer.offer or {}).get("description") or "",
            "responsibilities": (offer.offer or {}).get("responsibilities") or [],
        }
    )
    if not requirements:
        return _SemanticState(False, "offer_has_no_requirements")

    offer_rows = list(
        session.scalars(
            select(OfferChunk).where(OfferChunk.offer_id == offer.id)
        )
    )
    by_ref = {(row.kind, row.source_ref): row for row in offer_rows}
    aligned: list[tuple[semantic.Requirement, OfferChunk]] = []
    for requirement in requirements:
        row = by_ref.get((requirement.kind, requirement.source_ref))
        if row is None:
            return _SemanticState(False, "offer_chunks_not_synced")
        if row.embedding is None or row.model_name != EMBEDDING_MODEL:
            return _SemanticState(False, "offer_chunks_stale")
        aligned.append((requirement, row))
    if len(offer_rows) != len(requirements):
        # Extra rows mean the offer was rebuilt without a sync; the matched
        # subset would silently ignore a requirement.
        return _SemanticState(False, "offer_chunks_not_synced")

    totals, current = _chunk_counts(session, parse_ids)
    for parse_id in parse_ids:
        if totals.get(parse_id, 0) == 0 or current.get(parse_id, 0) != totals.get(
            parse_id, 0
        ):
            logger.info(
                "semantic_disabled reason=candidate_chunks_stale parse_id=%s",
                parse_id,
            )
            return _SemanticState(False, "candidate_chunks_stale")

    evidence = list(
        session.scalars(
            select(Chunk)
            .where(
                Chunk.parse_id.in_(list(parse_ids)),
                Chunk.kind.in_(_EVIDENCE_KINDS),
                Chunk.model_name == EMBEDDING_MODEL,
                Chunk.embedding.is_not(None),
            )
            .order_by(Chunk.parse_id, Chunk.kind, Chunk.source_ref)
        )
    )
    if not evidence:
        return _SemanticState(False, "no_evidence_chunks")

    req_vectors = np.asarray(
        [row.embedding for _requirement, row in aligned], dtype=np.float64
    )
    chunk_vectors = np.asarray(
        [row.embedding for row in evidence], dtype=np.float64
    )
    owners = [str(row.parse_id) for row in evidence]
    matches = semantic.score_requirements(
        req_vectors,
        chunk_vectors,
        owners,
        requirements=[requirement for requirement, _row in aligned],
    )
    return _SemanticState(
        True,
        "ready",
        requirements=tuple(requirement for requirement, _row in aligned),
        chunks=tuple(evidence),
        matches=matches,
    )


def _semantic_breakdown(
    matches: Sequence[semantic.RequirementMatch], state: _SemanticState
) -> list[dict[str, Any]]:
    """Per-requirement explanation; the evidence is the winning chunk."""
    items: list[dict[str, Any]] = []
    for match in matches:
        evidence = (
            state.chunks[match.chunk_indices[0]] if match.chunk_indices else None
        )
        items.append(
            {
                "requirement": match.requirement.text,
                "kind": match.requirement.kind,
                "source_ref": match.requirement.source_ref,
                "score": round(match.score, 4),
                "coverage": round(match.coverage, 4),
                "evidenced": match.evidenced,
                "evidence": _snippet(evidence.text) if evidence else "",
                "evidence_ref": evidence.source_ref if evidence else "",
            }
        )
    return items


def match_offer_candidates(
    session: Session,
    offer: Offer,
    *,
    limit: int = 20,
    offset: int = 0,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Rank all current profiles against ``offer`` (see module docstring)."""
    offer_json = offer.offer or {}

    # --- offer side -----------------------------------------------------
    offer_skill_rows = session.execute(
        select(OfferSkill.kind, OfferSkill.skill_id, Skill.canonical, Skill.aliases)
        .join(Skill, Skill.id == OfferSkill.skill_id)
        .where(OfferSkill.offer_id == offer.id)
    ).all()
    by_kind: dict[str, dict[int, str]] = {"required": {}, "preferred": {}, "other": {}}
    aliases_by_id: dict[int, Any] = {}
    for kind, skill_id, canonical, aliases in offer_skill_rows:
        by_kind.setdefault(kind, {})[skill_id] = canonical
        aliases_by_id[skill_id] = aliases
    required_ids = set(by_kind.get("required", {}))
    preferred_ids = set(by_kind.get("preferred", {}))
    other_ids = set(by_kind.get("other", {}))

    text_patterns: dict[int, re.Pattern[str]] = {}
    for skill_id, canonical in {
        **by_kind.get("required", {}),
        **by_kind.get("preferred", {}),
    }.items():
        pattern = _text_pattern(canonical, aliases_by_id.get(skill_id))
        if pattern is not None:
            text_patterns[skill_id] = pattern

    unknown_skills = [str(item) for item in (offer_json.get("unknown_skills") or [])]
    unknown_tokens: dict[str, set[str]] = {
        phrase: _distinctive_tokens(phrase) for phrase in unknown_skills
    }

    offer_languages = _offer_languages(offer)
    required_languages = [
        item for item in offer_languages if item["requirement"] == "required"
    ]

    offer_min_years = offer.min_years
    if offer_min_years is None:
        experience = offer_json.get("experience") or {}
        if isinstance(experience, dict):
            offer_min_years = experience.get("min_years")

    offer_edu_min = offer.education_level_min or ""
    if not offer_edu_min:
        level = offer_json.get("education_level") or {}
        if isinstance(level, dict):
            offer_edu_min = str(level.get("min") or "")
    offer_edu_rank = _degree_rank(offer_edu_min)

    # --- candidate side ---------------------------------------------------
    profiles = list(
        session.scalars(
            select(Profile)
            .join(Document, Document.id == Profile.document_id)
            .where(Document.deleted_at.is_(None))
        ).all()
    )
    parse_ids = [profile.parse_id for profile in profiles]

    skills_by_parse: dict[uuid.UUID, set[int]] = {}
    languages_by_parse: dict[uuid.UUID, dict[str, str | None]] = {}
    education_by_parse: dict[uuid.UUID, tuple[int, str]] = {}
    if parse_ids:
        for parse_id, skill_id in session.execute(
            select(ProfileSkill.parse_id, ProfileSkill.skill_id).where(
                ProfileSkill.parse_id.in_(parse_ids)
            )
        ).all():
            skills_by_parse.setdefault(parse_id, set()).add(skill_id)

        for parse_id, lang_iso, cefr in session.execute(
            select(
                ProfileLanguage.parse_id,
                ProfileLanguage.lang_iso,
                ProfileLanguage.cefr,
            ).where(ProfileLanguage.parse_id.in_(parse_ids))
        ).all():
            if not lang_iso:
                continue
            current = languages_by_parse.setdefault(parse_id, {})
            known = current.get(lang_iso)
            if known is None or (cefr and CEFR_RANK.get(cefr, 0) > CEFR_RANK.get(known, 0)):
                current[lang_iso] = cefr

        for parse_id, degree_level in session.execute(
            select(ProfileEducation.parse_id, ProfileEducation.degree_level)
            .where(ProfileEducation.parse_id.in_(parse_ids))
            .distinct()
        ).all():
            rank = _degree_rank(degree_level)
            if rank > education_by_parse.get(parse_id, (0, ""))[0]:
                education_by_parse[parse_id] = (rank, degree_level)

    folded_text_by_parse: dict[uuid.UUID, str] = {}
    review_by_parse: dict[uuid.UUID, list[str]] = {}
    if parse_ids:
        for parse_id, text_value in session.execute(
            select(Profile.parse_id, TextExtraction.text)
            .join(Parse, Parse.id == Profile.parse_id)
            .join(TextExtraction, TextExtraction.id == Parse.extraction_id)
            .where(Profile.parse_id.in_(parse_ids))
        ).all():
            folded_text_by_parse[parse_id] = fold(text_value or "")

        for parse_id, raw in session.execute(
            select(SkillReview.parse_id, SkillReview.raw).where(
                SkillReview.parse_id.in_(parse_ids)
            )
        ).all():
            review_by_parse.setdefault(parse_id, []).append(raw)

    canonical_by_id = {
        skill_id: canonical
        for kind_map in by_kind.values()
        for skill_id, canonical in kind_map.items()
    }

    def names(ids: set[int]) -> list[str]:
        return sorted(canonical_by_id[skill_id] for skill_id in ids if skill_id in canonical_by_id)

    semantic_state = _load_semantic_state(
        session, offer, [profile.parse_id for profile in profiles]
    )

    # --- scoring ------------------------------------------------------------
    scored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for profile in profiles:
        candidate_skills = skills_by_parse.get(profile.parse_id, set())
        matched_required = candidate_skills & required_ids
        matched_preferred = candidate_skills & preferred_ids
        matched_other = candidate_skills & other_ids
        candidate_languages = languages_by_parse.get(profile.parse_id, {})

        # Text-evidence fallback: skills the profile link missed (e.g.
        # mentioned only in CV prose, or canonicalised after this profile
        # was normalized) still count, but stay visibly separate.
        folded_text = folded_text_by_parse.get(profile.parse_id, "")
        via_text_required: set[int] = set()
        via_text_preferred: set[int] = set()
        if folded_text:
            for skill_id in required_ids - candidate_skills:
                pattern = text_patterns.get(skill_id)
                if pattern is not None and pattern.search(folded_text):
                    via_text_required.add(skill_id)
            for skill_id in preferred_ids - candidate_skills:
                pattern = text_patterns.get(skill_id)
                if pattern is not None and pattern.search(folded_text):
                    via_text_preferred.add(skill_id)
        effective_required = matched_required | via_text_required
        effective_preferred = matched_preferred | via_text_preferred

        components: list[tuple[float, float]] = []
        if required_ids:
            components.append(
                (_WEIGHT_REQUIRED, len(effective_required) / len(required_ids))
            )
        if preferred_ids:
            components.append(
                (_WEIGHT_PREFERRED, len(effective_preferred) / len(preferred_ids))
            )

        language_entries: list[dict[str, Any]] = []
        credits: list[float] = []
        for item in offer_languages:
            iso = item["lang_iso"]
            present = bool(iso) and iso in candidate_languages
            candidate_level = candidate_languages.get(iso) if present else None
            credit: float | None = None
            met: bool | None = None
            if item["requirement"] == "required":
                credit, met = _language_credit(
                    item["level_required"], candidate_level, present
                )
                credits.append(credit)
            elif item["requirement"] == "preferred":
                met = present
            language_entries.append(
                {
                    "language": item["language"],
                    "lang_iso": iso,
                    "requirement": item["requirement"],
                    "level_required": item["level_required"],
                    "candidate_present": present,
                    "candidate_level": candidate_level,
                    "credit": credit,
                    "met": met,
                }
            )
        if required_languages:
            components.append((_WEIGHT_LANGUAGES, sum(credits) / len(credits)))

        # Full-time months are the honest signal for "years of experience"
        # requirements; total (incl. internships) is only the fallback.
        if profile.exp_months_fulltime > 0:
            experience_months = profile.exp_months_fulltime
            experience_basis = "fulltime"
        else:
            experience_months = profile.exp_months_total
            experience_basis = "total"
        candidate_years = experience_months / 12.0
        experience_met: bool | None = None
        if offer_min_years:
            experience_met = candidate_years >= offer_min_years
            components.append(
                (
                    _WEIGHT_EXPERIENCE,
                    min(1.0, candidate_years / offer_min_years),
                )
            )

        candidate_rank, candidate_level_name = education_by_parse.get(
            profile.parse_id, (0, "")
        )
        education_met: bool | None = None
        education_credit: float | None = None
        if offer_edu_rank:
            education_met = candidate_rank >= offer_edu_rank
            if education_met:
                education_credit = 1.0
            elif candidate_rank == offer_edu_rank - 1:
                education_credit = 0.5
            else:
                education_credit = 0.0
            components.append((_WEIGHT_EDUCATION, education_credit))

        # Semantic evidence: one component, only when the whole response is
        # on the current model (see _load_semantic_state). A candidate with
        # no evidence chunks scores 0 here rather than losing the component,
        # so every candidate keeps the same denominator.
        semantic_value = 0.0
        semantic_matches: list[semantic.RequirementMatch] = []
        if semantic_state.ready:
            semantic_matches = semantic_state.matches.get(
                str(profile.parse_id), []
            )
            semantic_value = semantic.aggregate(semantic_matches)
            components.append((_WEIGHT_SEMANTIC, semantic_value))

        # Display-only hints for unscored unknown skills: a raw,
        # uncanonicalised candidate skill sharing a distinctive token.
        unknown_hints: list[dict[str, str]] = []
        seen_hints: set[tuple[str, str]] = set()
        for raw in review_by_parse.get(profile.parse_id, []):
            raw_tokens = _distinctive_tokens(raw)
            if not raw_tokens:
                continue
            for phrase, tokens in unknown_tokens.items():
                if tokens & raw_tokens and (phrase, raw) not in seen_hints:
                    seen_hints.add((phrase, raw))
                    unknown_hints.append({"unknown": phrase, "candidate_raw": raw})

        total_weight = sum(weight for weight, _ratio in components)
        score = (
            round(100.0 * sum(w * r for w, r in components) / total_weight, 1)
            if total_weight
            else 0.0
        )

        match = {
            "document_id": str(profile.document_id),
            "parse_id": str(profile.parse_id),
            "full_name": profile.full_name,
            "city": profile.city_norm,
            "country_iso": profile.country_iso,
            "score": score,
            "breakdown": {
                "required_matched": names(matched_required),
                "required_matched_via_text": names(via_text_required),
                "required_missing": names(
                    required_ids - candidate_skills - via_text_required
                ),
                "preferred_matched": names(matched_preferred),
                "preferred_matched_via_text": names(via_text_preferred),
                "preferred_missing": names(
                    preferred_ids - candidate_skills - via_text_preferred
                ),
                "other_matched": names(matched_other),
                "unknown_hints": unknown_hints,
                "languages": language_entries,
                "experience": {
                    "offer_min_years": offer_min_years,
                    "candidate_years": round(candidate_years, 1),
                    "basis": experience_basis,
                    "met": experience_met,
                },
                "education": {
                    "offer_min": offer_edu_min or None,
                    "candidate_level": candidate_level_name or None,
                    "credit": education_credit,
                    "met": education_met,
                },
                "semantic": _semantic_breakdown(semantic_matches, semantic_state),
                "semantic_score": (
                    round(semantic_value, 4) if semantic_state.ready else None
                ),
            },
        }
        sort_key = (
            -score,
            -len(effective_required),
            profile.last_end_date is None,
            -(profile.last_end_date.toordinal() if profile.last_end_date else 0),
            str(profile.parse_id),
        )
        scored.append((sort_key, match))

    scored.sort(key=lambda pair: pair[0])
    profiles_scored = len(scored)
    if min_score is not None:
        scored = [pair for pair in scored if pair[1]["score"] >= min_score]
    page = [match for _key, match in scored[offset : offset + limit]]

    return {
        "offer_id": str(offer.id),
        "scoring_version": (
            SCORING_VERSION if semantic_state.ready else FALLBACK_SCORING_VERSION
        ),
        "semantic_available": semantic_state.ready,
        "semantic_status": semantic_state.reason,
        "offer_needs_review": bool((offer.meta or {}).get("needs_review")),
        "profiles_scored": profiles_scored,
        "unscored_unknown_skills": unknown_skills,
        "required_skills": names(required_ids),
        "preferred_skills": names(preferred_ids),
        "other_skills": names(other_ids),
        "total": len(scored),
        "limit": limit,
        "offset": offset,
        "min_score": min_score,
        "matches": page,
    }
