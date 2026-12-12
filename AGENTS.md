# AGENTS.md

Recruitment automation. The implemented pipeline is **document → text → structured JSON**; embeddings are a prototype, and matching/ranking are not wired end to end. `main.py` is a placeholder, not an entrypoint.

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

- The root README calls this "planned", but BM25 + dense + hybrid retrieval already exist. Import submodules directly, e.g. `from embedding.bm25 import build_index` (`embedding/__init__.py` is empty).
- `build_index` requires each CV dict to have an `id`; `load_cvs()` on the synthetic corpus does.
- `hybrid_search` / `search_offer` only accept `fusion="rrf"`. The `fusion="raw"` calls in `embedding/tests/embedding_demo.ipynb` are stale and raise `ValueError`.
- Dense retrieval downloads `paraphrase-multilingual-MiniLM-L12-v2` on first use. No test suite, only the demo notebook.

## Avoid

- Treating `main.py` or `evaluation_dataset/scripts/test_vlm.py` as pipeline entrypoints. The latter needs `OPENROUTER_API_KEY` in `.env` (currently empty) and is a one-off VLM probe.
- Adding pytest/ruff/CI config or "fixing" gitignored data paths without being asked.
