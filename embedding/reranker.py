"""Optional cross-encoder reranker (second-stage).

Usage:
    from embedding.reranker import rerank

    reranked = rerank(query, docs, top_k=5)
    # docs: [{"id": "cv_001", "text": "..."}, ...]
    # -> [{"id": "cv_001", "score": 0.42, "text": "..."}, ...]

The model is loaded lazily and downloaded on first use.
"""

from __future__ import annotations

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None
_model_name = None


def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL):
    """Load a CrossEncoder once, then reuse it."""
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(model_name)
        _model_name = model_name
    return _model


def rerank(query: str, documents: list[dict], top_k: int | None = None, model_name: str = DEFAULT_RERANKER_MODEL):
    """Rerank documents for a query using a cross-encoder.

    Args:
        query: Search/query text.
        documents: Items with at least ``id`` and ``text`` keys.
            Extra keys are preserved in the output.
        top_k: Return only the top_k items (default: all).
        model_name: CrossEncoder model name.

    Returns:
        New list of dicts sorted by descending reranker score, with a ``score`` field.
    """
    if not documents:
        return []
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    model = get_reranker(model_name)
    pairs = [(query, doc.get("text", "")) for doc in documents]
    scores = model.predict(pairs)

    ranked = []
    for doc, score in zip(documents, scores):
        item = dict(doc)
        item["score"] = float(score)
        ranked.append(item)

    ranked.sort(key=lambda item: (-item["score"], str(item.get("id", ""))))
    if top_k is None:
        return ranked
    return ranked[:top_k]


def rerank_results(
    query: str,
    results: list[tuple],
    texts_by_id: dict[str, str],
    top_k: int | None = None,
    model_name: str = DEFAULT_RERANKER_MODEL,
):
    """Rerank hybrid/search results.

    Args:
        query: Search/query text.
        results: Sequence of ``(candidate_id, score, ...)`` tuples (as returned by
            ``hybrid_search``/``search_offer``).
        texts_by_id: Mapping candidate_id -> text to score.
        top_k: Return only top_k items.

    Returns:
        List of dicts: ``{"id", "score", "text", "original_score"}``.
    """
    documents = []
    for row in results:
        candidate_id = row[0]
        original_score = row[1] if len(row) > 1 else None
        documents.append(
            {
                "id": candidate_id,
                "text": texts_by_id.get(candidate_id, ""),
                "original_score": original_score,
            }
        )
    return rerank(query, documents, top_k=top_k, model_name=model_name)
