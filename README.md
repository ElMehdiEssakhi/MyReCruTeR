# PFA Recrutement — recruitment automation

A recruitment automation project. It takes a batch of applications (PDFs and scans),
understands each candidate, and is meant to rank them against a job offer with a shortlist
and a justification a recruiter can act on.

Most of the engineering risk is at the front: CVs arrive in incompatible layouts, some are
scans, and nothing downstream is worth anything if the fields are wrong. So this
repository starts by building and measuring that foundation — **document → text →
structured JSON** — and treats it as a first stage with hard numbers, not a demo.

## How it fits together

| Stage | Input → output | Status |
|---|---|---|
| 0. Corpus | synthetic CVs + ground-truth JSON, used to score every stage | **done** — `cv_benchmark` |
| 1. Ingestion | PDF / scan folder → text per document | **done** — `cv_pipeline` |
| 2. Structuring | text → candidate JSON (identity, experiences, education, skills, languages, certifications) | **done** — `syntax` |
| 3. Semantic layer | candidate JSON → embeddings | **partial** — `backend/` (bge-m3 chunks) |
| 4. Matching | candidate + job offer → fit score | **partial** — `backend/` (`matching-1.1` / `2.0`) |
| 5. Recommendation | whole batch → ranked shortlist + explanations | planned |

The JSON schema in `syntax/schema.py` is the contract between stages: it already matches
the ground truth in `cv_benchmark/data/json/`, so later stages can be scored with the same
infrastructure. `syntax.parse(..., refine=...)` also reserves a hook for an LLM fallback
(unused for now).

```
PDF / scan ──> route: digital | ocr ──> text ──> structured JSON
                                                        │
                                                        ▼
                                        embeddings + matching      (planned)
                                                        │
                                                        ▼
                                        ranked shortlist + reasons (planned)
```

`main.py` is a placeholder for the future end-to-end entry point. Nothing beyond
structured extraction is implemented yet.

## What works today

| Module | Role | Entry point |
|---|---|---|
| [`cv_benchmark/`](cv_benchmark/) | labelled corpus + comparison of extractors, per input type × layout | `01_generate_data.py` … `06_decision_table.py` |
| [`cv_pipeline/`](cv_pipeline/) | routes each PDF to PyMuPDF (`digital`) or RapidOCR (`ocr`) | `python -m cv_pipeline.cli` |
| [`syntax/`](syntax/) | text → structured JSON, with per-field evaluation | `python -m syntax.bench`, `from syntax import parse` |

**Extractor benchmark** (30 CVs × 3 layouts, 36 scans):

| input | `one_column` | `sidebar` | `table` |
|---|---|---|---|
| digital (90 PDFs) | **pymupdf** 1.000 · 0.01 s | **pymupdf** 1.000 · 0.01 s | **pymupdf** 1.000 · 0.01 s |
| scan_light (19) | **rapidocr** 0.989 · 5.9 s | **rapidocr** 0.994 · 6.0 s | **docling_rapidocr** 0.995 · 10.5 s |
| scan_heavy (17) | **rapidocr** 1.000 · 5.6 s | **rapidocr** 0.992 · 5.9 s | **docling_rapidocr** 0.976 · 15.3 s |

Metric is `field_recall` per cell. Docling without OCR adds nothing to a clean PDF for
500× the time of PyMuPDF; Docling with OCR collapses on degraded `sidebar` scans
(lateral column read as a figure). Details and counter-tests:
[`cv_benchmark/README.md`](cv_benchmark/README.md).

**Router:** 126/126 decisions match the expected route (90 `digital`, 36 `ocr`), with an
automatic escalation to OCR when a digital extraction returns under 50 characters.
See [`cv_pipeline/README.md`](cv_pipeline/README.md).

**Parser:** 0.996 overall on the same 126 PDFs; 1.000 on the 90 native PDFs. OCR losses
are missing entries (recall), not misattributed fields. See
[`syntax/results/bench_all.md`](syntax/results/bench_all.md).

## Repository layout

```
cv_benchmark/          benchmark + synthetic corpus generator
  templates/           one_column.html, sidebar.html, table.html
  tessdata/            optional local fra.traineddata for Tesseract
  data/                json/ (ground truth, kept) + pdfs/ (generated, ignored)
  results/             results_*.csv, report_*.md, decision_table.*
  tests/               decision-table ranking tests
cv_pipeline/           router: PyMuPDF (digital) or RapidOCR (ocr)
  tests/               routing-rule tests (no extraction)
syntax/                rule-based text -> JSON parser
  parse_demo.ipynb     notebook, runs on plain text (no PDF)
  results/             bench_digital.*, bench_all.*
```

_Embeddings and matching live in `backend/` (see its README); recommendation and
the end-to-end ranking evaluation are still open._

## Requirements

- **Python 3.14** — pinned in `.python-version`.
- **[uv](https://docs.astral.sh/uv/)** (recommended). `pip` works too.
- **System tools** — only needed for the benchmark's PDF generation and some engines:

| Dependency | Needed by | Linux (Debian/Ubuntu) | Windows / macOS |
|---|---|---|---|
| Tesseract 5 + `fra` | benchmark families `ocr`, `layout` | `sudo apt install tesseract-ocr tesseract-ocr-fra` | Installer, add to `PATH` |
| Poppler | `03_make_scans.py` (`pdf2image`) | `sudo apt install poppler-utils` | Poppler release, add `bin` to `PATH` |
| Pango | `02_generate_pdfs.py` (WeasyPrint) | `sudo apt install libpango-1.0-0 libpangoft2-1.0-0` | macOS: `brew install pango`; Windows: MSYS2 (below) |
| — | `cv_pipeline`, `syntax` | *nothing* | *nothing* |

If you only want the router and the parser, skip every system dependency: PyMuPDF and
RapidOCR are pure Python wheels.

### Windows notes

- Tesseract's path is hard-coded in `cv_benchmark/extractors.py` (`TESSERACT_EXE`). Edit
  it if your install is elsewhere.
- No admin rights for the language pack? Drop `fra.traineddata` (and `eng.traineddata`)
  into `cv_benchmark/tessdata/`; it is picked up automatically.
  Models: <https://github.com/tesseract-ocr/tessdata_fast>.
- Pango for WeasyPrint: install MSYS2 with defaults, then in the **UCRT64** shell:
  `pacman -S mingw-w64-ucrt-x86_64-pango`.
- EasyOCR's first run downloads models and its progress bar breaks on a cp1252 console.
  Prime the cache once in UTF-8 mode:
  `python -X utf8 -c "from extractors import easyocr_"` (from `cv_benchmark/`).
- RapidOCR downloads its models on first use (~1 s); later runs reuse them.

## Setup

```bash
git clone <repository-url>
cd pfa_recrute
uv sync
```

`uv sync` creates `.venv/` and installs everything from `pyproject.toml` with the pinned
Python. Then activate it once per shell:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bat
:: Windows cmd
.venv\Scripts\activate.bat
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Check it:

```bash
python --version                # Python 3.14.x
python -c "import fitz, rapidocr, pandas; print('ok')"
```

Without activating, prefix commands with `uv run` instead of `python`, e.g.
`uv run python -m syntax.bench`.

**Without `uv`:** create a Python 3.14 venv and install the dependencies declared in
`pyproject.toml` (the list below mirrors it; `uv` + `uv.lock` remains the tested path):

```bash
python -m venv .venv
# activate, then:
pip install docling easyocr faker jinja2 jiwer numpy pandas pdf2image \
            "pdfminer.six" pdfplumber pillow pymupdf pypdf pytesseract \
            rapidfuzz rapidocr tabulate weasyprint
```

## Corpus and evaluation (`cv_benchmark`)

The sections below follow **dependency order** (corpus → router → parser), not the stage
numbers above. All commands here run from `cv_benchmark/`.

```bash
cd cv_benchmark

# 1. Ground truth: 30 CVs as JSON (deterministic with the seed)
python 01_generate_data.py --n 30 --seed 42
#    -> data/json/cv_001.json …

# 2. Native PDFs: one per CV × template
python 02_generate_pdfs.py
#    -> data/pdfs/cv_001__one_column__native.pdf … (90 files)
#    optional: --templates one_column sidebar

# 3. Degraded scans: 40% of the native PDFs, stratified per template
python 03_make_scans.py --ratio 0.4 --dpi 200
#    -> data/pdfs/*__scan_light.pdf and *__scan_heavy.pdf (36 files)
#    --clean regenerates them; --no-stratify samples globally

# 4. Evaluate one family. Outputs results/results_<family>.csv
python 04_evaluate.py --family classic
python 04_evaluate.py --family ocr
python 04_evaluate.py --family layout      # Docling, slow: hours on CPU

# 5. Markdown report for a family, or for all of them
python 05_report.py classic
python 05_report.py all

# 6. Regroup the same caches by input condition, then pick a winner per cell
python 04_evaluate.py --family digital --use-cache
python 04_evaluate.py --family scan --use-cache
python 06_decision_table.py                # -> results/decision_table.md + .csv
```

Useful variants:

```bash
python 04_evaluate.py --family classic --limit 5 --approaches pdfplumber  # quick test
python 06_decision_table.py --arm scan            # only scan cells
python 06_decision_table.py --metric cer          # lower is better
```

> `--limit` overwrites `results_<family>.csv` with the subset. Use it to smoke-test,
> not to produce reference numbers.

`--use-cache` reuses `results/extracted/<family>/<approach>/<pdf>.txt` and also borrows
caches from another family when the same approach was already run. Delete an approach's
cache folder after editing an extractor.

If `data/` is already populated (30 JSON + 126 PDFs), skip the first three commands.

## Ingestion: routing each document (`cv_pipeline`)

From the repository root (this is a package, not a script in a folder):

```bash
# Audit routing decisions only: no extraction, ~1 s for 126 PDFs
python -m cv_pipeline.cli cv_benchmark/data/pdfs --classify

# Extract a folder: one .txt + one .json per PDF
python -m cv_pipeline.cli cv_benchmark/data/pdfs --out out/cv --csv out/routes.csv

# A few files only
python -m cv_pipeline.cli cv_benchmark/data/pdfs --limit 5 --out out/demo

# Force a route (miscalibrated PDF, mixed document, comparison)
python -m cv_pipeline.cli cv_benchmark/data/pdfs/cv_001__sidebar__native.pdf \
    --force ocr --out out/forced
```

Programmatic use:

```python
from cv_pipeline import run

result = run("cv.pdf")
print(result.route, result.chars, result.reason)
print(result.text)
```

`run` never raises: failures land in `result.error`, and escalations are traced in
`result.fallbacks` / `result.notes`.

## Structuring text (`syntax`)

From the repository root. The parser takes **text**, not PDFs:

```python
from syntax import parse, parse_document

text = open("out/cv/cv_001__sidebar__native.txt", encoding="utf-8").read()

cv = parse(text)                  # dict matching cv_benchmark/data/json/*.json
cv["identity"]["email"]
cv["experiences"][0]["company"]

doc = parse_document(text)        # adds lang, confidence, warnings, interleaved
print(doc.lang, doc.confidence, doc.warnings)
```

Benchmark the parser against the ground truth (it calls `cv_pipeline.run` internally, so
the generated PDFs and the ground-truth JSON must exist first):

```bash
# 90 native PDFs (fast)
python -m syntax.bench

# All 126, scans included (~3 min), with saved outputs
python -m syntax.bench --route all --md syntax/results/bench_all.md \
                       --json syntax/results/bench_all.json

# One layout, a subset
python -m syntax.bench --layouts sidebar table --limit 12
```

Scores are per section and stricter than the benchmark's `field_recall`: they check that
a value is attached to the right object, not just present in the text.

For a PDF-free walkthrough on hand-written French CV text (one-column, sidebar, table,
edge cases), open [`syntax/parse_demo.ipynb`](syntax/parse_demo.ipynb) in VS Code or
Jupyter. Jupyter is not a project dependency; if needed:

```bash
uv run --with jupyterlab jupyter lab syntax/parse_demo.ipynb
```

## Semantic layer and recommendations

The `backend/` API implements the embedding and matching bullets below; the
recommendation, feedback and ranking-evaluation work is still open. The notes
describe the direction the structured output was designed for.

- **Embeddings** — embed each candidate once from the structured JSON (or a normalized
  text rendering of it), so vectors stay stable when the source layout changes. Store them
  with the candidate id and the schema version.
- **Matching** — score a candidate against a job offer with a hybrid: structured filters
  first (must-have skills, years of experience, languages, location), then semantic
  similarity for the rest. This is why structuring came first: the filters are exact
  fields, not guesses over raw text.
- **Recommendation** — rank the batch and return the top-k with the evidence behind each
  rank (matched skills, seniority, gaps), plus a path for recruiter feedback.
- **Evaluation** — reuse the labelled corpus and add `(candidate, offer, relevance)`
  labels; measure precision@k / nDCG instead of extraction F1.
- **Guardrails** — keep PII out of logs and embeddings where possible, document the
  scoring rules, and check for proxy bias (school, location, name origin) before shipping.

The `refine` hook in `syntax.parse` is where an LLM can recover fields the rules miss,
without making the whole pipeline depend on a model call.

## Tests

Fast unit tests, no PDF and no extraction, from the repository root:

```bash
python -m unittest discover -s cv_pipeline/tests -v
python -m unittest discover -s cv_benchmark/tests -v
```

`syntax/` does not have a test suite yet; `syntax/parse_demo.ipynb` covers its edge cases.

## Generated artifacts

| Path | Content | Versioned |
|---|---|---|
| `cv_benchmark/data/json/` | 30 ground-truth CVs | yes |
| `cv_benchmark/data/pdfs/` | 126 PDFs (90 native + 36 scans) | no (gitignored) |
| `cv_benchmark/results/extracted/` | extraction cache (`.txt`, `.err`, `times.json`) | no (gitignored) |
| `cv_benchmark/results/results_*.csv` | one row per PDF × approach | yes |
| `cv_benchmark/results/report_*.md` | per-family reports | yes |
| `cv_benchmark/results/decision_table.*` | winner per (input × layout) | yes |
| `out/` | router output (`.txt` + `.json`) | no |
| `syntax/results/bench_*.md` / `.json` | parser scores, aggregate and per document | kept with `syntax/` |

## Known limits

- **Routing is per document, not per page.** A mixed PDF (native pages + a scan) goes
  `digital` and loses the scanned page; extract pages separately or `--force ocr`.
- **Scanned `sidebar` loses reading order.** RapidOCR returns zones in detection order, so
  a lateral line can land mid-body. Field scores are unaffected, human reading is.
- **`syntax` confidence is per section and presence-based**, not a calibrated per-field
  probability; it only gates the (currently unused) `refine` hook.
- **The root pipeline stops at structured extraction.** Embeddings and offer matching
  live in `backend/`; there is no recommendation or feedback loop yet, and `main.py` does
  not run an end-to-end pipeline.
- **The corpus is synthetic.** 1.000 on digital PDFs is a regression baseline, not an
  estimate of accuracy on real resumes.

Deeper documentation: [`cv_benchmark/README.md`](cv_benchmark/README.md) (engines,
metrics, Docling failure analysis) and [`cv_pipeline/README.md`](cv_pipeline/README.md)
(routing rules, thresholds, escalation).
