"""Embedding-based CV retrieval and deterministic offer parsing (prototype).

Public API re-exports for convenience. Submodules can also be imported directly,
e.g. ``from embedding.bm25 import build_index`` or
``from embedding.offer_parse import parse_offer``.
"""

from embedding.bm25 import build_index, search
from embedding.dense import (
    build_dense_index,
    build_experience_index,
    dense_search,
    experience_search,
)
from embedding.documents import make_documents, tokenize
from embedding.hybrid import hybrid_search, offer_queries, search_offer
from embedding.loaders import load_cvs, load_labels, load_offers
from embedding.offers import Offer, SkillDictionary, stable_id
from embedding.reranker import get_reranker, rerank, rerank_results

__all__ = [
    "build_index",
    "search",
    "build_dense_index",
    "build_experience_index",
    "dense_search",
    "experience_search",
    "make_documents",
    "tokenize",
    "hybrid_search",
    "offer_queries",
    "search_offer",
    "load_cvs",
    "load_labels",
    "load_offers",
    "Offer",
    "SkillDictionary",
    "stable_id",
    "get_reranker",
    "rerank",
    "rerank_results",
]
