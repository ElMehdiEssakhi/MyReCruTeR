"""Step 3: dense embeddings, one vector per candidate per section."""
import numpy as np

from embedding.documents import make_documents

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
SECTIONS = ["experience", "projects", "skills", "education"]

_model = None


def get_model():
    """Load the model once, then reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def encode(texts, model=None):
    """Encode a list of texts. Vectors are normalized, so dot product = cosine."""
    model = model or get_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return np.array(vectors)


def build_dense_index(cvs, model=None):
    ids = []
    texts = {}
    for section in SECTIONS:
        texts[section] = []

    for cv in cvs:
        ids.append(cv["id"])
        docs = make_documents(cv)
        for section in SECTIONS:
            texts[section].append(docs[section])

    index = {"ids": ids, "vectors": {}}
    for section in SECTIONS:
        vectors = encode(texts[section], model)
        # empty section -> zero vector, so its score is 0
        for i in range(len(texts[section])):
            if texts[section][i].strip() == "":
                vectors[i] = 0.0
        index["vectors"][section] = vectors
    return index


def dense_search(index, query, section, top_k=5, model=None):
    query_vector = encode([query], model)[0]
    scores = index["vectors"][section] @ query_vector

    results = []
    for i in range(len(scores)):
        results.append((index["ids"][i], float(scores[i])))
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results[:top_k]

def build_experience_index(cvs, model=None):
    """One vector per experience (not per CV)."""
    owner_ids = []   # which CV each vector belongs to
    texts = []
    for cv in cvs:
        for exp in cv["experiences"]:
            text = exp["title"] + " " + exp["company"] + " " + " ".join(exp["bullets"])
            texts.append(text)
            owner_ids.append(cv["id"])
    vectors = encode(texts, model)
    return {"owner_ids": owner_ids, "vectors": vectors}


def experience_search(exp_index, cv_ids, query, model=None):
    """Score of a CV = best score among its experiences."""
    query_vector = encode([query], model)[0]
    scores = exp_index["vectors"] @ query_vector

    best = {}
    for cid in cv_ids:
        best[cid] = 0.0
    for i in range(len(scores)):
        cid = exp_index["owner_ids"][i]
        if scores[i] > best[cid]:
            best[cid] = float(scores[i])

    results = list(best.items())
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results