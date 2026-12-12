
"""Step 4: Combine BM25 and dense retrieval using weighted RRF."""

from embedding.bm25 import search
from embedding.dense import dense_search, experience_search

RRF_K = 60


def rrf_scores(results):
    """Convert ranked results into reciprocal rank scores."""
    scores = {}

    for rank, (candidate_id, score) in enumerate(results, start=1):
        if score > 0:
            scores[candidate_id] = 1 / (RRF_K + rank)

    return scores


def hybrid_search(
    bm25_index,
    dense_index,
    exp_index,
    query,
    section,
    alpha=0.5,
    top_k=5,
    fusion="rrf"
):
    """Combine BM25 and dense rankings using weighted RRF."""

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    if fusion != "rrf":
        raise ValueError("Only 'rrf' fusion is supported")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    candidate_ids = list(dict.fromkeys(bm25_index["ids"]))
    n = len(candidate_ids)

    bm25_results = search(
        bm25_index, query, section, top_k=n
    )

    if section == "experience":
        dense_results = experience_search(
            exp_index, candidate_ids, query
        )
    else:
        dense_results = dense_search(
            dense_index, query, section, top_k=n
        )

    bm25_scores = rrf_scores(bm25_results)
    dense_scores = rrf_scores(dense_results)

    results = []

    for candidate_id in candidate_ids:
        bm25_score = bm25_scores.get(candidate_id, 0.0)
        dense_score = dense_scores.get(candidate_id, 0.0)

        final_score = (
            (1 - alpha) * bm25_score
            + alpha * dense_score
        )

        results.append((candidate_id, final_score))

    results.sort(key=lambda item: (-item[1], item[0]))

    return results[:top_k]


def offer_queries(offer):
    """Build one search query for each CV section."""

    experience_parts = [
        offer.get("title", ""),
        offer.get("description", ""),
    ]
    experience_parts.extend(offer.get("responsibilities", []))

    project_parts = [
        offer.get("title", ""),
        offer.get("description", ""),
    ]
    project_parts.extend(offer.get("responsibilities", []))
    project_parts.extend(offer.get("required_skills", []))
    project_parts.extend(offer.get("preferred_skills", []))

    skill_parts = offer.get("required_skills", []) + offer.get("preferred_skills", [])

    return {
        "experience": " ".join(p for p in experience_parts if p),
        "projects": " ".join(p for p in project_parts if p),
        "skills": " ".join(skill_parts),
        "education": " ".join(offer.get("education", [])),
    }


def search_offer(
    bm25_index,
    dense_index,
    exp_index,
    offer,
    weights,
    alpha=0.5,
    top_k=5,
    fusion="rrf"
):
    """
    Search all offer sections and combine their scores.

    Returns:
        (candidate_id, total_score, details_per_section)
    """

    if not weights:
        raise ValueError("At least one section weight is required")

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Section weights cannot be negative")

    total_weight = sum(weights.values())

    if total_weight <= 0:
        raise ValueError("Section weights must have a positive sum")

    queries = offer_queries(offer)

    candidate_ids = list(dict.fromkeys(bm25_index["ids"]))

    totals = {cid: 0.0 for cid in candidate_ids}
    details = {cid: {} for cid in candidate_ids}

    for section, weight in weights.items():

        if section not in queries:
            raise ValueError(f"Unknown CV section: {section}")

        if weight == 0:
            continue

        section_results = hybrid_search(
            bm25_index,
            dense_index,
            exp_index,
            queries[section],
            section,
            alpha=alpha,
            top_k=len(candidate_ids),
            fusion=fusion
        )

        for candidate_id, score in section_results:
            totals[candidate_id] += (
                weight / total_weight
            ) * score

            details[candidate_id][section] = round(score, 5)

    results = []

    for candidate_id in candidate_ids:
        results.append((
            candidate_id,
            totals[candidate_id],
            details[candidate_id]
        ))

    results.sort(key=lambda item: (-item[1], item[0]))

    return results[:top_k]
