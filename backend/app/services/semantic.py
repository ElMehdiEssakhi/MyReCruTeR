"""Requirement-level semantic scoring for offer -> candidate matching.

Pure functions and frozen configuration: nothing here imports the database,
SQLAlchemy or the encoder. ``services.matching`` supplies vectors loaded from
``offer_chunks``/``chunks``; ``embedding/eval.py`` supplies the same shape from
JSON. That is what lets the scoring be unit-tested without PostgreSQL.

**The model is a bi-encoder.** A cosine answers "does this piece of evidence
talk about the same thing as this requirement", not "is this requirement
satisfied". It blurs near-neighbours (Java/JavaScript), ignores negation
("pas besoin de 10 ans") and knows nothing about seniority. Those stay hard
constraints in the deterministic scorer; the semantic component only rewards
free-text evidence that the exact matcher cannot see.

**Scores are calibrated, not raw cosines.** bge-m3 cosine values occupy a
narrow band; ``coverage`` maps them to [0, 1] per requirement kind with
``lo``/``hi``. The values below are PLACEHOLDERS: they were not fitted on
labelled pairs yet (``embedding/eval.py`` is the tool that will replace them)
and must not be confused with MiniLM constants, which sit lower.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

# Frozen starting point. ``top_k`` = 2 means "mean of the two best chunks":
# one strong bullet plus one supporting bullet, robust to a single lucky hit.
# Weights order the units inside the semantic component (title is a hint,
# a duty is the actual requirement).
SEMANTIC_CONFIG: dict[str, Any] = {
    "top_k": 2,
    "evidence_threshold": 0.5,
    "weights": {
        "title": 0.10,
        "summary": 0.30,
        "responsibility": 1.0,
    },
    "lo": {
        "title": 0.35,
        "summary": 0.35,
        "responsibility": 0.35,
    },
    "hi": {
        "title": 0.70,
        "summary": 0.70,
        "responsibility": 0.70,
    },
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Requirement:
    """One embeddable offer unit.

    ``must_have`` exists so a future policy can gate on it; every free-text
    unit is ``False`` today, because the parser does not distinguish
    "responsibility" from "must-have responsibility". The real hard
    constraints are the required skills, which are matched exactly and never
    through this module.
    """

    kind: str
    text: str
    source_ref: str
    weight: float
    must_have: bool = False


@dataclass(frozen=True)
class RequirementMatch:
    """How well one candidate's evidence covers one requirement."""

    requirement: Requirement
    score: float
    coverage: float
    evidenced: bool
    chunk_indices: tuple[int, ...]


def _squash(text: str) -> str:
    return " ".join(str(text).split())


def offer_requirements(offer: Mapping[str, Any]) -> list[Requirement]:
    """Return the offer's embeddable units in a deterministic order.

    ``offer`` is the offer JSON (``title``, ``description``,
    ``responsibilities``) - the same mapping ``services.offers`` builds for
    ``offer_chunks``. Required and preferred skills are intentionally absent:
    they are exact-match constraints handled by ``services.matching``, and a
    bi-encoder would happily "match" a skill the CV only mentions in order to
    say the candidate does not have it.
    """
    weights = SEMANTIC_CONFIG["weights"]
    requirements: list[Requirement] = []

    title = _squash(offer.get("title") or "")
    if title:
        requirements.append(
            Requirement("title", title, "title", weights["title"])
        )

    description = str(offer.get("description") or "")
    for index, sentence in enumerate(_SENTENCE_END.split(description)):
        text = _squash(sentence)
        if text:
            requirements.append(
                Requirement(
                    "summary", text, f"description:{index}", weights["summary"]
                )
            )

    for index, duty in enumerate(offer.get("responsibilities") or []):
        text = _squash(duty)
        if text:
            requirements.append(
                Requirement(
                    "responsibility",
                    text,
                    f"responsibility:{index}",
                    weights["responsibility"],
                )
            )
    return requirements


def coverage(cos: float, kind: str, config: Mapping[str, Any] = SEMANTIC_CONFIG) -> float:
    """Map a raw cosine to [0, 1] for one requirement kind."""
    lo = float(config["lo"].get(kind, 0.35))
    hi = float(config["hi"].get(kind, 0.70))
    if hi <= lo:
        raise ValueError(f"semantic hi must exceed lo for kind {kind!r}")
    return float(min(1.0, max(0.0, (float(cos) - lo) / (hi - lo))))


def score_requirements(
    req_vectors: Any,
    chunk_vectors: Any,
    owner_ids: Sequence[str],
    *,
    requirements: Sequence[Requirement],
    top_k: int | None = None,
    config: Mapping[str, Any] = SEMANTIC_CONFIG,
) -> dict[str, list[RequirementMatch]]:
    """Score every requirement against every candidate's evidence chunks.

    ``req_vectors``   [R, D] one row per requirement, L2-normalised.
    ``chunk_vectors`` [C, D] one row per candidate chunk, L2-normalised.
    ``owner_ids``     [C] candidate id owning each chunk row.

    A candidate's score for a requirement is the *mean of the top-k cosines*
    over its own chunks (``top_k=1`` is a plain max). Taking the best evidence
    is deliberate: a CV is a set of evidence, and a requirement needs only one
    piece of it. Aggregating over all chunks (or over all chunk kinds) would
    punish candidates for having long, unrelated experience.

    Returns ``{candidate_id: [RequirementMatch, ...]}`` in requirement order,
    with the winning chunk indices for the evidence string. Ties are broken by
    chunk index so the result is deterministic.
    """
    requests = np.asarray(req_vectors, dtype=np.float64)
    chunks = np.asarray(chunk_vectors, dtype=np.float64)
    owners = list(owner_ids)

    if chunks.ndim != 2:
        raise ValueError("chunk_vectors must be 2-D")
    if requests.ndim != 2:
        raise ValueError("req_vectors must be 2-D")
    if chunks.shape[0] != len(owners):
        raise ValueError("owner_ids must have one entry per chunk row")
    if requests.shape[1] != chunks.shape[1]:
        raise ValueError(
            f"dimension mismatch: requirements {requests.shape[1]} != chunks "
            f"{chunks.shape[1]}"
        )
    if len(requirements) != requests.shape[0]:
        raise ValueError("one Requirement per req_vectors row is required")

    k = int(config["top_k"]) if top_k is None else int(top_k)
    if k <= 0:
        raise ValueError("top_k must be positive")

    by_owner: dict[str, list[int]] = {}
    for index, owner in enumerate(owners):
        by_owner.setdefault(str(owner), []).append(index)

    result: dict[str, list[RequirementMatch]] = {owner: [] for owner in by_owner}
    threshold = float(config["evidence_threshold"])

    for req_index, vector in enumerate(requests):
        sims = chunks @ vector
        requirement = requirements[req_index]
        for owner, indices in by_owner.items():
            # Deterministic: highest cosine first, chunk index breaks ties.
            ranked = sorted(
                indices, key=lambda i: (-float(sims[i]), i)
            )[: min(k, len(indices))]
            score = float(np.mean([sims[i] for i in ranked])) if ranked else 0.0
            cov = coverage(score, requirement.kind, config)
            result[owner].append(
                RequirementMatch(
                    requirement=requirement,
                    score=score,
                    coverage=cov,
                    evidenced=cov >= threshold,
                    chunk_indices=tuple(ranked),
                )
            )
    return result


def aggregate(
    matches: Sequence[RequirementMatch],
    config: Mapping[str, Any] = SEMANTIC_CONFIG,
) -> float:
    """Weighted mean coverage of one candidate; the 2.0 component value."""
    total = sum(match.requirement.weight for match in matches)
    if total <= 0:
        return 0.0
    return sum(
        match.coverage * match.requirement.weight for match in matches
    ) / total


__all__ = [
    "Requirement",
    "RequirementMatch",
    "SEMANTIC_CONFIG",
    "aggregate",
    "coverage",
    "offer_requirements",
    "score_requirements",
]
