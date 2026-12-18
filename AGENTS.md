# AGENTS.md

Recruitment automation. The root pipeline is **document → text → structured JSON**; `backend/` adds **chunks → embeddings → offer matching** (1.1 deterministic, 2.0 adds one semantic component). `main.py` is a placeholder, not an entrypoint.

`README.md` is the full command reference and benchmark log. This file only records what is easy to get wrong.

## Environment

- Python **3.14** (`.python-version`), deps in `pyproject.toml` + `uv.lock`. Prefer `uv sync` / `uv run`, or the existing `.venv` (on Windows: `.venv\Scripts\python.exe`).
- There is **no pytest, ruff, mypy, or CI config**. Tests are stdlib `unittest`; there is no lint/typecheck step to run.
- Tesseract / Poppler / Pango are only needed to regenerate `cv_benchmark` PDFs/scans or run its `ocr`/`layout` families. `cv_pipeline`, `syntax`, and `llm_parse` need no system tools.

## Commands

Module commands run from the repo root. `cv_benchmark/*.py` scripts must run **from inside `cv_benchmark/`** (they use top-level imports such as `from common import ...`).

| Task | Command |
|---|---|
| Audit routing (no extraction, ~1 s/126 PDFs) | `python -m cv_pipeline.cli cv_benchmark/data/pdfs --classify` |
| Extract files/folder | `python -m cv_pipeline.cli PATH... --out out [--csv out/routes.csv] [--force ocr]` |
| Rule parser benchmark | `python -m syntax.bench` (native) · `--route all` (scans, ~3 min) |
| All fast tests | `python -m unittest discover -s cv_pipeline/tests -v` and `-s cv_benchmark/tests -v` |
| One test | `python -m unittest cv_pipeline.tests.test_routing.DecideTests.TEST_NAME -v` |
| Local LLM benchmark | `python -m llm_parse.benchmark [--limit 1] [--models ...] [--json-schema]` |
| Regenerate corpus (only if missing) | `cd cv_benchmark; python 01_generate_data.py --n 30 --seed 42; python 02_generate_pdfs.py; python 03_make_scans.py --ratio 0.4 --dpi 200` |

`04_evaluate.py --limit` **overwrites** `results_FAMILY.csv` — smoke-test only. `--family layout` (Docling) takes hours.

## Data and contracts

- `syntax/schema.py` and `cv_benchmark/data/json/*.json` are the JSON contract. The gold files also carry `id`, `lang`, `labels`, `date_style`, `incomplete`; `from_dict` ignores extras. **Do not strip or "normalize" the gold JSONs.**
- `cv_benchmark/data/pdfs/`, `results/extracted/`, `real_cvs/`, `real_cvs_gold_jsons/`, `evaluation_dataset/real_cvs/`, and `llm_parse/benchmark/{texts,results}/` are **gitignored**. Never `git add -f` them: they are large, generated, or confidential.
- A fresh clone has the 30 gold JSONs but not the 126 PDFs/scans; regenerate before `syntax.bench`.
- `real_cvs_gold_jsons/` are **draft and unverified** (`_evaluation.review_status = "draft"`, `labeler = null`), not gold. `evaluation_dataset/labeling_guideline.md` explicitly forbids using pipeline output as gold annotations. Scores against them are relative, not accuracy.
- `real_cvs/` and `evaluation_dataset/real_cvs/` hold **images, not text**. Extract text with `cv_pipeline.run(image)`. `cv_pipeline/layout.py` restores two-column reading order (main column, then sidebar) from OCR boxes; it refuses date rails and sidebars under 20 % width, and it does not split a box that already merges two columns.

## Pipeline behavior

- `cv_pipeline.run` captures extraction failures in `result.error`; check it along with `result.fallbacks` and `result.notes` instead of expecting an exception.
- Routing is per document, not per page; a mixed PDF goes `digital` and loses scanned pages. Use `--force ocr` or split the pages.
- `syntax.parse(text)` returns the contract dict; `parse_document(text)` adds `lang`, `confidence`, `warnings`, `interleaved`. `refine=` is the LLM hook and is unused by the rule parser.
- `syntax.bench` scores with `syntax.evaluate` (attachment-aware), stricter than `cv_benchmark`'s `field_recall`. Dates are compared as exact compact strings, so `"2021"` ≠ `"31 mai 2021"`.

## Local models (`llm_parse`)

- Needs Ollama at `http://localhost:11434` (`ollama serve`). Available here: `gemma3:1b`, `qwen2.5:1.5b`, `qwen3.5:4b`.
- `qwen3.5:4b` is a **thinking model**: pass `think=False` (top-level Ollama field) or it can spend the whole `num_predict` budget in `message.thinking` and return empty `content`. The client supports this; non-thinking models ignore it.
- 4B on CPU is ~2–4 min/CV. `qwen2.5:1.5b` can enter a repetition loop and hit `num_predict` (~400 s); that is a model failure, not a hang.
- `parse_text` returns `data=empty()` when `json_ok=False`; always check `json_ok`/`error`. It retries invalid JSON once but skips repair on `done_reason=length`.
- Model settings live in `llm_parse/benchmark/config.py`; OCR text cache in `llm_parse/benchmark/texts/`.

## Embedding prototype (`embedding/`)

- BM25 + dense + hybrid retrieval are standalone here; the root README calls the stage "partial", and this package is not what the API runs. Import submodules directly, e.g. `from embedding.bm25 import build_index` (`embedding/__init__.py` is empty).
- `build_index` requires each CV dict to have an `id`; `load_cvs()` on the synthetic corpus does.
- `hybrid_search` / `search_offer` only accept `fusion="rrf"`. The `fusion="raw"` calls in `embedding/tests/embedding_demo.ipynb` are stale and raise `ValueError`.
- `dense.py` still uses `paraphrase-multilingual-MiniLM-L12-v2` (384-d) and downloads it on first use. That space is **legacy** and not comparable to the backend's bge-m3 vectors.
- `embedding/eval.py` is the A/B of `matching-1.1` vs `matching-2.0`. It needs graded human pairs in `embedding/data/pairs.json` (not committed) and exits with an explanation otherwise; `--labels … --allow-binary` runs the plumbing on the binary synthetic labels and prints that the numbers prove nothing.

## Backend (`backend/`)

- Tests need Postgres: `backend/scripts/run_tests.py` migrates `TEST_DATABASE_URL` then runs `unittest` (199 tests). The dev container is `ats-backend-db-1`.
- Embeddings are `BAAI/bge-m3`, 1024-d, **CLS** pooled, L2-normalised, run with `transformers` + `torch` (`app.services.embeddings.Encoder`). Do **not** wrap it in `SentenceTransformer`: the cached snapshot has no `modules.json`/`1_Pooling`, so it silently mean-pools into a different space.
- `max_length` is 1024 and oversize text raises instead of truncating. Inline embedding happens after commit when `EMBED_AFTER_PARSE` is on (upload/reparse, offer creation) and never rolls back the parse or offer; `python -m app.cli embed [--offers|--offer-id|--parse-id|--force]` is the backfill job.
- `matching-2.0` blends semantic coverage at weight 0.20, so the 1.1 shares renormalise (required 60% → 50%). It applies only when the offer **and every candidate in the response** carry current-model vectors; otherwise the whole response is `matching-1.1` with a `semantic_status` reason. Never mixed. Reverse matching (`GET /profiles/{parse_id}/matches`, profile → offers) reuses the same pair scorer and the same strict gate (every offer must be current; `semantic_blocker_offer_id` names a blocking offer).
- Calibration (`lo`/`hi` in `app.services.semantic`, the 0.20 weight) is a placeholder until `embedding/eval.py` runs on held-out graded labels.
- Offers have `status` (`draft | published`, migration 0011; parsed and pre-existing rows are `published`). `POST /offers` accepts `{"text": ...}` or `{"fields": {...}, "status": ...}`; `PATCH /offers/{id}` edits fields and/or status. Drafts are excluded from matching (`/offers/{id}/matches` returns 409; reverse matching skips them). Structured fields normalize through parser helpers (`parser_name="manual"`); editing any offer via `PATCH` stores it as manual.
- `/profiles?q` is full-text search (OR-ed lexemes, `ts_rank_cd`) and **filters**; it is no longer chunk-cosine ranking, and `distance` was removed from the response.

## Avoid

- Treating `main.py` or `evaluation_dataset/scripts/test_vlm.py` as pipeline entrypoints. The latter needs `OPENROUTER_API_KEY` in `.env` (currently empty) and is a one-off VLM probe.
- Adding pytest/ruff/CI config or "fixing" gitignored data paths without being asked.
