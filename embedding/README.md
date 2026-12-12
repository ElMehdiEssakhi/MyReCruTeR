# embedding (prototype)

Retrieval/matching layer for **CV ↔ job offer**. Given an offer, it ranks CVs from most relevant to least relevant.

## Simple explanation (for beginners)

Think of it like a search engine for CVs:

1. **Split CVs into sections (chunks)**
   - Each CV is split into: `experience`, `projects`, `skills`, `education`.
   - This is better than embedding the whole CV as one big block.

2. **Convert text to vectors (embeddings)**
   - Text is converted into numbers (vectors) so the computer can compare meaning.
   - Similar meaning => vectors close to each other.

3. **Build a query from the job offer**
   - We take the offer title/description/skills/responsibilities and turn them into search queries.

4. **Search in 2 ways (hybrid)**
   - **BM25** = keyword search (exact words like `Python`, `SQL`, `Docker`).
   - **Dense search** = semantic search (similar meaning even if wording is different).
   - We combine both with **RRF** (`alpha` controls dense weight).

5. **Rank CVs**
   - Each section gets a score, section scores are weighted, then CVs are sorted best -> worst.

6. **Optional reranker (2nd stage)**
   - A cross-encoder reranker can re-check top candidates more precisely (`top-N -> rerank -> top-k`).

## What is implemented

- `documents.py` — builds section text from CV JSON (`experience`, `projects`, `skills`, `education`). `projects` is optional.
- `bm25.py` — BM25 index/search per section.
- `dense.py` — dense embedding index/search per section + per-experience vectors.
- `hybrid.py` — RRF fusion + `hybrid_search()` / `search_offer()`.
- `reranker.py` — optional cross-encoder reranker (`get_reranker`, `rerank`, `rerank_results`).
- `loaders.py` — loads CVs/offers/labels JSON.
- `evaluate.py` / `diagnose.py` / `__main__.py` — evaluation, debugging, CLI.
- `tests/` — demo notebook + unit tests.
- `data/` — offers and labels. `results/baseline.json` — saved baseline.

## Current chunking (synthetic corpus)

- 30 CVs × 4 sections = **120 section chunks**
- **83 experience-level dense chunks** (one vector per experience entry)
- `projects` is supported, but current synthetic CVs have 0 project entries

## Data

- CVs: `cv_benchmark/data/json/*.json` (same schema as `syntax/schema.py`)
- Offers: `embedding/data/offers/*.json`
- Labels: `embedding/data/labels.json` (heuristic, not expert-validated)
- Baseline: `embedding/results/baseline.json`

## Usage

Run from the repo root.

```bash
# Evaluate (loads CVs/offers/labels, builds indexes, prints metrics)
python -m embedding.evaluate --alpha 0.7 --out embedding/results/baseline.json
# or: python -m embedding eval --alpha 0.7 --out embedding/results/baseline.json

# Diagnose one offer (shows top 5 + missed relevant CVs and per-section ranks)
python -m embedding.diagnose offer_01 --alpha 0.7
# or: python -m embedding diagnose offer_01 --alpha 0.7

# Search/rank CVs for a stored offer
python -m embedding search --offer offer_01 --alpha 0.7 --top-k 5
```

Programmatic:

```python
from embedding import build_index, build_dense_index, build_experience_index, search_offer, load_cvs, load_offers

cvs = load_cvs()
offers = load_offers()
bm25 = build_index(cvs)
dense = build_dense_index(cvs)
exp = build_experience_index(cvs)

results = search_offer(
    bm25, dense, exp, offers[0],
    weights={"experience": 0.5, "skills": 0.4, "education": 0.1},
    alpha=0.7, top_k=5,
)
# [(candidate_id, score, {"experience": ..., "skills": ..., "education": ...}), ...]
```

Optional reranker (second stage):

```python
from embedding import rerank
from embedding.documents import make_documents

# example: rerank candidate texts for a query
docs = [{"id": cv["id"], "text": " ".join(make_documents(cv).values())} for cv in cvs]
reranked = rerank("python backend django api", docs, top_k=5)
# [{"id": "cv_001", "text": "...", "score": 3.14}, ...]
```

## Tests

```bash
python -m unittest discover -s embedding/tests -v
```

Tests cover deterministic parts (tokenization, BM25, RRF/validation, reranker logic with mocks). They do **not** download models.

## Limits

- Prototype only; not wired into an end-to-end matching/ranking pipeline.
- Small synthetic evaluation set and hand-made labels.
- `hybrid_search`/`search_offer` support only `fusion="rrf"`.
- Dense/reranker models are downloaded on first use.
- Loaders use paths relative to the repo root.
