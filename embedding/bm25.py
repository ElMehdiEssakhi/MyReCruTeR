"""Step 2: BM25 index, one index per section."""
from rank_bm25 import BM25Okapi

from embedding.documents import make_documents, tokenize

SECTIONS = ["experience", "skills", "education", "summary"]


def build_index(cvs):
    """cvs: list of parsed CV dicts (must have an 'id' key).
    Returns a dict: ids + one BM25 index per section."""
    ids = []
    tokens_by_section = {}
    for section in SECTIONS:
        tokens_by_section[section] = []

    for cv in cvs:
        ids.append(cv["id"])
        docs = make_documents(cv)
        for section in SECTIONS:
            tokens_by_section[section].append(tokenize(docs[section]))

    index = {"ids": ids, "bm25": {}}
    for section in SECTIONS:
        index["bm25"][section] = BM25Okapi(tokens_by_section[section])
    return index


def search(index, query, section, top_k=5):
    """Return the top_k (candidate_id, score) for a query on one section."""
    query_tokens = tokenize(query)
    scores = index["bm25"][section].get_scores(query_tokens)

    results = []
    for i in range(len(scores)):
        results.append((index["ids"][i], float(scores[i])))
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results[:top_k]