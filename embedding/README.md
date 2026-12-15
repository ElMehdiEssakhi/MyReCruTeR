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
- `eval.py` — A/B of backend `matching-1.1` vs `matching-2.0` on labelled
  offer/CV pairs (see [Matching 2.0](#matching-20-backend-vs-this-prototype)).
- `tests/` — demo notebook + unit tests.
- `data/` — offers and labels. `results/baseline.json` — saved baseline.

## Matching 2.0 (backend) vs this prototype

The API's matcher is not this package. `backend/app/services/matching.py` is
the deterministic scorer (`matching-1.1`), and `matching-2.0` adds one
semantic component on top of it:

- model: **`BAAI/bge-m3`**, 1024-d, **CLS pooling**, L2-normalised, no
  query/passage prefix (`backend/app/services/embeddings.py`). Do not wrap it
  in `SentenceTransformer`: the cached snapshot has no `modules.json` /
  `1_Pooling`, so it silently mean-pools and lands in a different space
  (cosine ~0.80 with the real CLS vector).
- evidence units: profile chunks (`summary`, `experience`, one `bullet` per
  bullet >= 5 words) against offer units (`title`, description sentences,
  duties) in `offer_chunks`; required/preferred skills stay exact-match and
  are never compared by vector.
- scoring: mean of the top-2 cosines per requirement, calibrated to [0, 1]
  with per-kind `lo`/`hi` (`backend/app/services/semantic.py`), weighted 0.20
  inside the overall score.
- gating: it applies only when **every** candidate and the offer carry
  current-model vectors; otherwise the whole response is 1.1. Never mixed.

`dense.py` in this package still uses
`paraphrase-multilingual-MiniLM-L12-v2` at 384-d. That space is **legacy**:
it is kept because `bm25/hybrid/evaluate` benchmarks depend on it, and its
vectors are not comparable to the backend's bge-m3 vectors. A new retrieval
experiment should use `app.services.embeddings.Encoder`.

`python -m embedding.eval` reads graded pairs from
`embedding/data/pairs.json` (`grade` 0/1/2, optional per-requirement
`evidenced` labels), grid-searches `lo`/`hi` and the 0.20 weight on tuning
offers, and reports nDCG@10 / P@5 / R@20 on held-out offers only. That file is
**not committed**: no graded human labels exist yet, so the script exits with
an explanation instead of scoring synthetic data. `--labels
embedding/data/labels.json --allow-binary` runs the plumbing on the binary
labels, with degraded grades (2/0) and a warning in the output.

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

# A/B the backend's matching-1.1 vs matching-2.0 (needs graded pairs.json)
python -m embedding.eval --holdout 2 --json embedding/results/matching_ab.json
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
  The production matcher is `backend/app/services/matching.py`.
- Small synthetic evaluation set and hand-made labels.
- `hybrid_search`/`search_offer` support only `fusion="rrf"`.
- Dense/reranker models are downloaded on first use.
- Loaders use paths relative to the repo root.

### bge-m3 / semantic component

- **Calibration is unvalidated.** The `lo`/`hi` values in
  `SEMANTIC_CONFIG` and the 0.20 weight are placeholders, not fitted values.
  `embedding/eval.py` is the tool that replaces them; until it has run on
  held-out graded labels, 2.0 ranking quality is unknown.
- **Near-neighbours blur.** A bi-encoder scores "Java" and "JavaScript" as
  close, and "5 ans d'expérience React" close to "10 ans". Required skills
  are matched exactly and seniority/languages/education stay deterministic for
  this reason.
- **Negation is invisible.** "Pas besoin de management" embeds almost like
  "management". Do not read a high cosine as "the candidate has it".
- **Seniority is invisible.** The vector encodes topics, not years; the
  experience and education components keep that role.
- **Missing required skills only lower the score.** No disqualification, so a
  high semantic score can still sit above a candidate who fails a hard
  requirement; read `required_missing` with the score.
