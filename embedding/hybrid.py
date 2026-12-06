
"""Step 4: Combine BM25 and dense scores."""

from embedding.bm25 import search
from embedding.dense import dense_search

RRF_K = 60


def rrf_scores(results):
    """Convert search results into rank-based scores."""
    scores = {}

    for rank, (cid, score) in enumerate(results, start=1):
        if score <= 0:
            scores[cid] = 0.0
        else:
            scores[cid] = (RRF_K + 1) / (RRF_K + rank)

    return scores


def raw_scores(results, divide_by_max):
    """Normalize positive scores when requested."""
    high = max((score for _, score in results), default=0.0)

    scores = {}

    for cid, score in results:
        score = max(score, 0.0)

        if divide_by_max:
            score = score / high if high > 0 else 0.0

        scores[cid] = score

    return scores


def hybrid_search(bm25_index, dense_index, query, section,
                  alpha=0.5, top_k=5, fusion="rrf"):
    """Combine BM25 and dense scores."""

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    if fusion not in ("rrf", "raw"):
        raise ValueError("fusion must be 'rrf' or 'raw'")

    n = len(bm25_index["ids"])

    bm25_results = search(
        bm25_index, query, section, top_k=n
    )

    dense_results = dense_search(
        dense_index, query, section, top_k=n
    )

    if fusion == "rrf":
        bm25_scores = rrf_scores(bm25_results)
        dense_scores = rrf_scores(dense_results)
    else:
        bm25_scores = raw_scores(bm25_results, divide_by_max=True)
        dense_scores = raw_scores(dense_results, divide_by_max=False)

    candidate_ids = set(bm25_index["ids"]) | set(dense_index["ids"])

    results = []

    for cid in candidate_ids:
        bm25_score = bm25_scores.get(cid, 0.0)
        dense_score = dense_scores.get(cid, 0.0)

        final_score = (
            alpha * dense_score
            + (1 - alpha) * bm25_score
        )

        results.append((cid, final_score))

    results.sort(key=lambda pair: pair[1], reverse=True)

    return results[:top_k]


def offer_queries(offer):
    """Build one query for each CV section."""

    experience_parts = [offer["title"], offer["description"]]

    for line in offer["responsibilities"]:
        experience_parts.append(line)

    skill_parts = []

    for skill in offer["required_skills"]:
        skill_parts.append(skill)

    for skill in offer["preferred_skills"]:
        skill_parts.append(skill)

    return {
        "experience": " ".join(experience_parts),
        "skills": " ".join(skill_parts),
        "education": " ".join(offer["education"]),
    }


def search_offer(bm25_index, dense_index, offer, weights,
                 alpha=0.5, top_k=5, fusion="rrf"):
    """Search multiple sections and combine their scores."""

    queries = offer_queries(offer)

    total_weight = sum(weights.values())

    if total_weight <= 0:
        raise ValueError("Section weights must have a positive sum")

    totals = {}

    candidate_ids = set(bm25_index["ids"]) | set(dense_index["ids"])

    for cid in candidate_ids:
        totals[cid] = 0.0

    for section, weight in weights.items():

        if section not in queries:
            raise ValueError(f"Unknown CV section: {section}")

        section_results = hybrid_search(
            bm25_index,
            dense_index,
            queries[section],
            section,
            alpha=alpha,
            top_k=len(candidate_ids),
            fusion=fusion
        )

        for cid, score in section_results:
            totals[cid] += (weight / total_weight) * score

    results = list(totals.items())

    results.sort(key=lambda pair: pair[1], reverse=True)

    return results[:top_k]
