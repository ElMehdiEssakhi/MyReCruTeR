# ATS CV backend

Backend for a CV ingestion pipeline (French / English / Moroccan market). It
turns PDFs into a stable CV JSON contract, stores every extraction and parse,
and exposes a protected FastAPI surface for review and search.

The extractor is the two-route router adapted from `cv_pipeline`: PyMuPDF for
clean text layers, RapidOCR for scans and garbled layers. Two parsers ship:
`regex_basic` (offline placeholder, committed default) and `hybrid`
(vendored regex+LLM parser, opt-in via `PARSER=hybrid` in a local `.env`).

```
inbox/ ──(size stable twice)──> TextExtractor ──> text_extractions
                                                   │
                                                   v
                                              CVParser ──> parses (JSONB)
                                                   │
                                                   v
                                            current parse + meta
```

## Layout

```
backend/
  app/
    config.py                 environment settings
    db.py                     engine/session factory
    models.py                 SQLAlchemy 2.x models
    contracts/                frozen interfaces + name registries
    extractors/               implementations (default: pymupdf_router)
    parsers/                  implementations (default: regex_basic; hybrid vendored in _hybrid/)
    repositories/             implementations (SQLAlchemy)
    services/                 pipeline, files, search, deletion, serialization
    api/                      FastAPI app, auth, routes
    worker.py                 single-worker inbox poller
    cli.py                    ingest / reextract / purge / worker commands
  alembic/                    migrations (initial schema)
  docker/                     Postgres init script, optional app Dockerfile
  scripts/
    evaluate.py               offline evaluation harness (not the API)
    run_tests.py              migrate test DB + run unittest
    manage.py                 db-reset / migrate helpers
    dev.ps1                   Windows-friendly task runner
  tests/
  docker-compose.yml
  .env.example
  Makefile
  README.md
```

## Prerequisites

- Python **3.11+** (the repository virtualenv is Python 3.14; all tests here ran
  on 3.14.5).
- Docker Desktop (or another Docker engine with Compose v2). **No host Postgres
  is required or assumed.**
- The Python dependencies from `requirements.txt` / `pyproject.toml`. RapidOCR
  ships its PP-OCRv6 models inside the `rapidocr` package; no model download or
  Tesseract install is required. OCR pages are rendered by PyMuPDF, so Poppler
  is not required either.

```powershell
# from the repository root
uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt
# test-only extras
uv pip install --python .venv\Scripts\python.exe httpx pypdf reportlab
```

## 1. Configure

```powershell
cd backend
Copy-Item .env.example .env
# edit .env; every value in .env.example is fake
```

Important variables:

| Variable | Meaning |
|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | database created by the Compose container |
| `POSTGRES_TEST_DB` | second database created once by the init script |
| `DATABASE_URL` | host URL, e.g. `postgresql+psycopg://ats:...@127.0.0.1:5432/ats_cv` |
| `TEST_DATABASE_URL` | test database, must contain `test` in its name |
| `INBOX_DIR`, `PROCESSED_DIR`, `FAILED_DIR` | host folders used by the watcher |
| `EXTRACTOR`, `PARSER`, `REPOSITORY` | registry names selected by config |
| `PARSER_MODEL`, `OLLAMA_BASE_URL` | hybrid parser only: LLM tag (default `numind/nuextract3:Q4_K_M`; `none` disables calls) and Ollama endpoint |
| `POLL_INTERVAL_SECONDS`, `STABLE_POLLS` | watcher polling / half-write guard |
| `MIN_TEXT_CHARS` | texts shorter than this stop at `needs_review` (default 50) |
| `AUTH_MODE` | `api_key`, `basic` or `none`; default `api_key` |
| `API_KEY` / `BASIC_AUTH_*` | API protection secrets |
| `DOCS_ENABLED` | `true` serves `/docs`, `/redoc`, `/openapi.json` without a key; default `false` |
| `MAX_UPLOAD_BYTES` | upload size cap |
| `RETENTION_DAYS` | `0` disables purge; a positive value enables it |
| `FREELM_API_BASE`, `FREELM_API_KEY`, `FREELM_MODEL` | OpenAI-compatible endpoint/credentials and fixed tool-calling model for the offer agent (`auto` is rejected) |
| `OFFER_AGENT_API_BASE_URL`, `OFFER_AGENT_*_TIMEOUT_SECONDS`, `OFFER_AGENT_MAX_TOOL_STEPS`, `OFFER_AGENT_RETRY_DELAY_SECONDS` | agent save endpoint base URL and timeouts / retry / tool-step bounds |
| `REAL_CV_DIR` | evaluation harness only; never read by the API |

`.env` is gitignored. `.env.example` contains fake values only.

## 2. Database (Docker only)

The Compose file pins **`pgvector/pgvector:pg17`**. It publishes the database on
`127.0.0.1` only; change `POSTGRES_PORT` if 5432 is already in use. Credentials
come from `.env`. A named volume `ats-backend_pgdata` holds the data directory.

```powershell
docker compose up -d --wait db
docker compose ps
```

The default `docker compose up -d` starts **only the database**. The optional
app container is behind the `app` profile:

```powershell
docker compose --profile app up -d --build
```

### Test database

The init script creates `$POSTGRES_TEST_DB` in the same container the first time
the volume is initialised. Tests never use the dev database:

- `scripts/run_tests.py` refuses a URL whose database name does not contain
  `test`, and refuses a URL equal to `DATABASE_URL`.
- It runs `alembic upgrade head` against `TEST_DATABASE_URL`, then the unittest
  suite with `DATABASE_URL` removed from the child environment.

If the volume already existed before you added `POSTGRES_TEST_DB`, recreate it
with `make db-reset` (this deletes the volume).

### Migrations

```powershell
python -m alembic upgrade head
# or
make migrate
```

The migration chain enables `CREATE EXTENSION IF NOT EXISTS vector`, creates all
tables, generated tsvector, GIN/btree indexes and the `chunks`/`offer_chunks`
tables, and sizes both embedding columns at `vector(1024)` (`BAAI/bge-m3`). No
manual `CREATE EXTENSION` step is required.

## 3. Run

```powershell
# API (host virtualenv)
python -m uvicorn app.api.main:create_app --factory --reload --host 127.0.0.1 --port 8000

# inbox worker (separate terminal)
python -m app.cli worker

# re-extract one stored document with the configured extractor
python -m app.cli reextract <document-id>

# email front door (separate terminal, only when MAIL_ENABLED=true)
python -m app.cli mail-fetch --dry-run   # login + preview; writes nothing
python -m app.cli mail-fetch --once      # one poll into data/inbox/
python -m app.cli mail-fetch --loop      # poll forever (MAIL_POLL_SECONDS)
python -m app.cli mail-fetch --status    # written/skipped/failed counters

# offer import (CLI-only; see "Offer import" below)
python -m app.cli scrape-offers --source rekrute --pages 1 --limit 20 --dry-run
python -m app.cli scrape-offers --source rekrute --pages 1 --limit 20
python -m app.cli import-offer --text-file .\offer.txt   # LinkedIn / Stagiaires: paste text
python -m app.cli import-offer --url https://www.rekrute.com/fr/offre-emploi-...-123.html
```

Windows task equivalents:

```powershell
.\scripts\dev.ps1 db-up
.\scripts\dev.ps1 migrate
.\scripts\dev.ps1 test
.\scripts\dev.ps1 run
.\scripts\dev.ps1 worker
```

`make` targets: `db-up`, `db-down`, `db-reset`, `migrate`, `migrate-test`,
`test`, `run`, `worker`, `purge`. The `purge` target passes `--yes`, so it is
destructive once `RETENTION_DAYS` is positive.

`db-reset` prompts for the word `delete`, then runs `docker compose down -v`,
recreates the database and migrates it.

### Re-extract a stored document

`reextract` reads the file at `documents.source_path` again, using the configured
`EXTRACTOR` and `PARSER`:

```powershell
python -m app.cli reextract 0f0d2c6e-...
```

It **replaces** the stored `text_extractions` row and its `parses` row: a
document keeps the latest extraction and the latest parse only. Output
is one tab-separated line with document status, extraction id, parse id, method,
character count and warning codes.

- Missing source file: prints the expected path and exits `1`; the document,
  its status and its history are unchanged.
- Empty/short text: keeps the new extraction, sets `needs_review`, and does not
  call the parser (`parse=none`).
- Extraction failure: sets `failed`, records the error code, and does not add an
  extraction row.
- Parse failure: keeps the new extraction, sets `failed`, exits `1`.

### Authentication

Every API route (including `/meta/registries`) is protected twice: by an HTTP
middleware and by the router dependency. With the default `AUTH_MODE=api_key`:

```powershell
curl.exe -H "X-API-Key: $env:API_KEY" http://127.0.0.1:8000/documents
```

`AUTH_MODE=basic` uses normal HTTP Basic and `BASIC_AUTH_USERNAME` /
`BASIC_AUTH_PASSWORD`. `AUTH_MODE=none` exists for local experiments only.
Selected secrets are compared in constant time; a missing secret fails closed
with HTTP 503.

### Local Swagger / OpenAPI

Swagger is off by default. Set `DOCS_ENABLED=true` (the local `.env` in this
working tree already does) and restart the API:

```powershell
$env:DOCS_ENABLED = "true"   # or edit .env
python -m uvicorn app.api.main:create_app --factory --reload
```

Then open `http://127.0.0.1:8000/docs`. Only `/docs`, `/redoc` and
`/openapi.json` are exempt from auth; `/documents`, `/candidates/search`,
`/meta/registries` and every other data route still return `401` without a key.
The OpenAPI schema declares an `ApiKeyAuth` header scheme (`X-API-Key`), so the
Swagger **Authorize** button appears and sends the key with each request.
With `DOCS_ENABLED=false`, the docs routes are not registered and return
`401`/`404`.

## 4. API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | multipart upload; same extraction/parse pipeline |
| `GET` | `/documents?status=&limit=&offset=` | list documents, filter by status |
| `GET` | `/documents/{id}` | status, extraction summary, current parse, meta |
| `POST` | `/documents/{id}/reparse?parser=<name>` | new parse from stored text |
| `POST` | `/documents/{id}/embed?force=false` | compute chunk embeddings (local model) |
| `DELETE` | `/documents/{id}` | hard delete file + text + parses + chunks |
| `GET` | `/candidates/search` | city, skills (`any`/`all`), languages, full text |
| `POST` | `/offers` | JSON `{"text": ...}` (parsed, published) **or** `{"fields": {...}, "status": "draft"\|"published"}` (structured manual offer; skills/dictionary/contract/remote/degree/languages normalized server-side, `parser_name: "manual"`); reposting the same ad/fields returns the existing row with `duplicate: true` |
| `GET` | `/offers?status=&limit=&offset=` | list offers, newest first; `status=draft\|published` filters |
| `GET` | `/offers/{id}` | full structured offer JSON + parse meta + `status` |
| `PATCH` | `/offers/{id}` | partial field update (`{"fields": {...}}`) and/or `{"status": "draft"\|"published"}`; rebuilds canonical skills/chunks and returns 409 on a duplicate hash |
| `DELETE` | `/offers/{id}` | hard-delete the offer (requirement units, vectors and skill links cascade); 404 if unknown |
| `GET` | `/offers/{id}/matches?limit=&offset=&min_score=` | rank every current profile against the offer (`scoring_version` says 1.1 or 2.0); 409 for a draft |
| `POST` | `/offers/agent/sessions` | create an offer-agent session (returns `thread_id`) |
| `GET` | `/offers/agent/sessions/{thread_id}` | session messages, current fields, review payload, save status |
| `POST` | `/offers/agent/sessions/{thread_id}/messages` | HR description / answer / revision request (JSON `{"message": ...}`); resumes the LangGraph interrupt when a draft awaits review |
| `POST` | `/offers/agent/sessions/{thread_id}/approve` | approve the pending draft version (`{"draft_version": N}`); saves exactly the reviewed fields through `POST /offers` as the caller; 409 for stale/unknown version |
| `GET` | `/profiles/{parse_id}/matches?limit=&offset=&min_score=` | rank every published offer for one profile (reverse of above; `limit` default 5, max 20; 404 for unknown/deleted profile) |
| `GET` | `/meta/registries` | registered names (diagnostic, no CV data) |

Search returns document/parse ids, city, received time and a short snippet;
pagination is `page` / `page_size` (max 100). It never returns the full CV.

Status flow:

```
new
 |-- failed            extractor error / unreadable file (no extraction row)
 |-- text_extracted
      |-- parsed        parser ran; no critical gap (see below)
      |-- needs_review  parser ran with a critical gap
      |-- needs_review  empty/short text: parser is never called
      `-- failed        parser raised (old parse row, if any, stays current)
```

Only **critical** gaps put the document in `needs_review`: missing
`identity.full_name`, no contact detail (email/phone), and neither an
experience nor an education entry (a generic schema-coercion `"cv"` flag also
counts). All other flags stay in `meta.needs_review` without changing the
status. Re-parsing replaces the previous parse row (one parse per document,
enforced by `uq_parses_document`).

## 5. Contracts and registries

Three frozen contracts live in `app/contracts/`:

```python
class TextExtractor(ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    def extract(self, pdf_bytes: bytes) -> {text, method, warnings}: ...

class CVParser(ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    def parse(self, text: str) -> {cv: CV, meta: Meta}: ...

class Repository(ABC):
    ...store/retrieve documents, extractions, parses...
```

Implementations are auto-discovered from `app/extractors`, `app/parsers` and
`app/repositories`. A selection is a name in `.env` (`EXTRACTOR`, `PARSER`,
`REPOSITORY`), never a hardcoded import.

### Built-in extractor: `pymupdf_router`

The default extractor adapts the two routes of `cv_pipeline`:

| Route | Engine | Used when |
|---|---|---|
| `digital` | PyMuPDF word layer, OCR disabled | the PDF has a clean, usable text layer |
| `ocr` | PyMuPDF page rendering at 200 dpi + RapidOCR PP-OCRv6 `fr` | scans, invisible text layers, `(cid:)` / garbled layers, or fewer than 50 usable characters from the digital route |

Routing is measured per document (text share, image area, invisible text, CID /
replacement characters, letter share). Layout complexity (columns, tables,
wide-gap lines) is measured too but stays on the `digital` route; it only
changes the reported reading-order expectations. Both routes rebuild visual
lines and restore two-column reading order (main column first, sidebar second).

Warnings emitted by this extractor:

- `empty_or_short_text` — fewer than 50 usable characters after extraction;
- `ocr_fallback` — the digital route was too short and OCR was tried;
- `scanned_pdf` / `garbled_text_layer` — OCR was chosen from page measurements;
- `page_extraction_failed:<n>` — individual pages could not be read.

Empty bytes, invalid PDFs and non-empty encrypted PDFs raise `empty_file`,
`invalid_pdf` and `encrypted_pdf`. Document-level routing is still per document,
not per page: a mixed PDF goes digital and can lose its scanned pages.

An existing local `.env` from the placeholder version must change
`EXTRACTOR=pypdf` to `EXTRACTOR=pymupdf_router`; the old name is no longer
registered.

### Add a new extractor

1. Create `app/extractors/my_extractor.py`.
2. Decorate the class and implement the interface:

```python
from app.contracts.registry import register_extractor
from app.contracts.text import TextExtractor

@register_extractor
class MyExtractor(TextExtractor):
    name = "my_extractor"
    version = "0.1.0"

    def extract(self, pdf_bytes: bytes):
        return {"text": "...", "method": "my_method", "warnings": []}
```

3. Set `EXTRACTOR=my_extractor` in `.env`.

The discovery uses `pkgutil.iter_modules`, so **no registry file needs editing**.
Missing/short text must be reported as the warning string `empty_or_short_text`;
the pipeline then stops at `needs_review` and never calls the parser.

### Built-in parsers

| `PARSER` | Behaviour |
|---|---|
| `regex_basic` (committed default) | Offline placeholder: email/phone only, everything else flagged. No Ollama needed; the test suite pins this parser explicitly. |
| `hybrid` | Vendored regex+LLM parser (`app/parsers/_hybrid/`): regex sections/fields, LLM (NuExtract 3 by default, NuExtract 1.x and chat models by tag) for experience blocks, education on regex failure, and the full-CV fallback. Requires Ollama at `OLLAMA_BASE_URL`; set `PARSER_MODEL=none` to disable LLM calls. Unreachable Ollama degrades to regex fields + `needs_review`, never a crash. |

Set `PARSER=hybrid` in a **local** `.env` to use it (committed default stays
`regex_basic`). The hybrid output does not populate the backend-only fields:
`projects` stays `[]`, and experience `start_iso`/`end_iso`/`is_current` stay
at schema defaults (`None`/`None`/`False`) — dates are kept verbatim in
`start`/`end` only.

### Add a new parser

Same pattern in `app/parsers/` with `@register_parser`, a `name`, a `version`,
and `parse(text)`. Set `PARSER=<name>`. The pipeline coerces the returned CV and
meta through the frozen schema, overwrites `meta.parser_name` /
`meta.parser_version` with the registry identity, and stores both with the parse.

### Add a repository

Implement `app/contracts/repository.py` in `app/repositories/`, decorate with
`@register_repository`, expose `name`/`version`, and set `REPOSITORY=<name>`.
The SQLAlchemy implementation accepts an optional `session=` or a `bind(session)`
call.

## 6. CV schema and coercion

`app/schemas/cv.py`, `schema_version = "1"`:

- `identity`: `full_name`, `email`, `emails`, `phone_raw`, `phone_e164`, `city`,
  `country`, `links[{kind,url}]`
- `summary`
- `experiences[]`: `title`, `company`, `type` (optional enum), `location`,
  `start`/`end` raw strings, `start_iso`/`end_iso` (`YYYY-MM` or null),
  `is_current`, `bullets`
- `projects[]`: `name`, `description`, `role`, raw + ISO dates,
  `technologies`, `url`, `bullets`
- `education[]`: `degree`, `field`, `institution`, `location`, `start_year`,
  `end_year` (strings)
- `skills[]`
- `languages[]`: `name`, `level` (raw), `level_cefr` (optional; only code should
  derive it from the raw level)
- `certifications[]`: `name`, `issuer`, `year`

Date of birth, nationality, marital status, photo and driving licence are
intentionally absent.

Coercion rules (`coerce_cv`) apply to everything a parser returns:

- `null` → `""` / `[]`;
- a string where a list is expected → one item, never characters;
- non-dict items in object lists are dropped;
- numbers become strings;
- legacy benchmark keys still work: `identity.phone` maps to `phone_raw`, and a
  certification string becomes `{name: ...}`;
- malformed data never raises; paths/types go into `meta.warnings` (values are
  not included).

`Meta` is stored separately and contains `sections_found`, `llm_calls`,
`llm_model`, `fallback_used`, `needs_review`, `source_by_field`, `warnings`,
`parser_name`, `parser_version`. `llm_model` is the tag the hybrid parser was
configured with (`""` when no model was called), so every stored parse records
which model produced it.

## 7. Full-text search

`text_extractions.search_vector` is a generated column:

```sql
to_tsvector('french', coalesce(text, '')) ||
to_tsvector('english', coalesce(text, ''))
```

French + English vectors are OR-combined. This covers the three target markets
without a language detector and avoids indexing the same document twice. Queries
split `q` into words and OR one `plainto_tsquery` per word and config
(`services.search.tsquery_expression`), ranked by `ts_rank_cd`. This replaced
`plainto_tsquery(q)`, which ANDs every word and made natural-language queries
return nothing. The same helper backs `/profiles?q`.
The column has a GIN index. `parses.cv` also has a GIN index, plus expression
indexes for `identity.city` and `skills`.

Skills and languages filters are case-insensitive. `skills_mode=all` requires
every requested skill; `any` requires at least one.

### Chunks and embeddings

Normalisation also writes `chunks`: one row per unit, never split by size.

| `kind` | One chunk per | Text |
|---|---|---|
| `summary` | CV | the summary paragraph |
| `experience` | experience entry | `Title — Company (2021-03–2024-06)`, then one bullet per line |
| `bullet` | bullet (>= 5 words) | the bullet, verbatim; the evidence unit semantic matching scores |
| `education` | CV | `bac+5: Master IA, EMSI (2025-2027)`, one line per entry |
| `skills` | CV | `Python, Docker, PostgreSQL` (canonical names, no heading) |

The level prefix is omitted when the degree could not be mapped (`unknown`).
Text is verbatim (case and wording kept, only whitespace collapsed) and is
redacted: name, e-mail, phone and link URLs become `[redacted]`. The raw text
and the structured PII stay in `text_extractions`, `parses` and `profiles`.
Bullets shorter than five words ("ETL.", "2024 - present") get no chunk: they
carry no retrievable evidence and would only add noise.

Embeddings are a separate job; loading the model in the ingest path would slow
every upload:

```powershell
python -m app.cli embed                      # candidate chunks and offer units
python -m app.cli embed --parse-id <uuid>    # one candidate
python -m app.cli embed --offers             # offer requirement units only
python -m app.cli embed --offer-id <uuid>    # one offer
python -m app.cli embed --force              # re-encode rows that already have a vector
```

After changing the chunk format, run `python -m app.cli backfill-derived`
first: it rebuilds the chunks (with `embedding = NULL`), so the next `embed`
run picks them up without `--force`. Offer units are synced by
`create_offer`: re-posting text is deduplicated, and `sync_offer_chunks` diffs
by `text_hash`, so only changed units lose their vector. With
`EMBED_AFTER_PARSE` on (the default), `POST /offers` also embeds the new units
on a separate transaction after the offer is committed, and a repost fills
units that still have no vector (the retry path when the model was down). A
model failure never loses the offer: it is logged, the units stay NULL, and
the matcher falls back to 1.1 until `embed --offers` runs.

`POST /documents/{id}/embed` does the same for one document. The job is
idempotent: a chunk is selected only when `embedding` is NULL or `model_name`
is not the current model; `--force` re-encodes regardless. It uses
`BAAI/bge-m3` (1024-d dense **CLS** vector, L2-normalised, so cosine distance
is a true cosine), which is an optional dependency (`pip install -e
"backend[embed]"` or the root environment). Without it the route returns `503
embedding_unavailable`. `/profiles?q=...` is PostgreSQL full-text search over
the extraction (OR-ed lexemes, `ts_rank_cd`), not vector ranking: a profile
that matches none of the words is excluded.

## 8. Offer matching

Offer lifecycle: parsed offers (`POST /offers {"text": ...}`) are stored
`published`. Structured manual offers (`{"fields": {...}}`, e.g. from the
frontend form or an agent) default to `published` but can be saved as `draft`,
edited field-by-field with `PATCH /offers/{id}`, and published later. Drafts
are hidden from reverse matching (`/profiles/{parse_id}/matches`) and their
forward match route returns `409`; publishing re-enables both and embeds any
changed requirement units. Manual fields mirror `JobOffer`; unknown skills stay
in `offer.unknown_skills` / `meta.needs_review` and are not linked in
`offer_skills`; missing-field review flags are computed the same way as parsed
offers. Editing any offer through `PATCH` (including a parsed offer) stores the
normalized fields with `parser_name: "manual"`.

### Offer drafting agent

The HR-facing offer agent lives in `app/services/offer_agent/`. It is a
LangGraph state machine (`graph.py`) backed by `PostgresSaver` checkpoints
(one `thread_id` per session) and a fixed tool-calling `ChatOpenAI` model
(`llm.py`, pointing at the OpenAI-compatible `FREELM_API_BASE` with
`FREELM_MODEL`; `auto` is rejected). The only model-facing tool is
`draft_offer`: factual fields must be grounded in the HR conversation text;
only `description` and `responsibilities` may be model-generated and are
marked `generated` in the review payload. Missing required fields (e.g.
`title`) stay empty and the agent asks HR; enum values come only from the
backend schema. Validation failures and invalid model output are retried once
and then surfaced as a clear error, with a per-message tool-step limit.

A complete draft pauses at a LangGraph `interrupt` showing every endpoint
field, its source (`hr` / `generated` / `empty`) and `draft_version`. The
model is never given `create_offer` or an approval tool. Approval is bound to
one `draft_version`; any revision increments it and requires fresh approval.
No save side effect happens before the interrupt. On approval, `save_offer`
calls the existing `POST /offers` endpoint (`{"fields": ..., "status":
"published"}`) with the caller's `X-API-Key`/`Authorization` header forwarded
transiently through a context variable — credentials never enter graph
state, checkpoints or logs. `save_status` becomes `saved` only after a
successful response with an offer id. Timeouts/5xx are reconciled by checking
the deterministic structured offer hash before one retry; if existence cannot
be verified the status becomes `unknown` and HR is told to check the offers
list. Endpoint `422` errors surface the failing field paths.

`GET /offers/{id}/matches` scores every current profile and returns the
component breakdown. Two versions exist and a response is never mixed:

- **`matching-1.1`** — deterministic. Weights: required skills 0.60, preferred
  0.15, languages 0.15, experience 0.05, education 0.05, renormalised over the
  parts the offer specifies. A required skill missing from `profile_skills` but
  present in the extracted text still counts, labelled `*_matched_via_text`.
- **`matching-2.0`** — adds one semantic component (weight 0.20) from
  `services.semantic`: the offer's free-text units (title, description
  sentences, duties) are compared to the candidate's evidence chunks (summary,
  experience block, per-bullet chunks), scored as the mean of the top-2
  cosines and calibrated per requirement kind. The 1.1 weights do not change,
  so the totals renormalise: required skills 60% → 50% of the score
  (0.60 / 1.20). Falling back to 1.1 restores the 1.1 shares exactly.
- **Gate**: 2.0 is used only when the offer *and every candidate in the
  response* carry current-model vectors on all their chunks. One stale row
  returns `scoring_version: "matching-1.1"` for the whole response with
  `semantic_available: false` and a `semantic_status` reason
  (`candidate_chunks_stale`, `offer_chunks_stale`, `offer_chunks_not_synced`,
  `offer_has_no_requirements`, `no_evidence_chunks`). Turn 2.0 on with
  `python -m app.cli embed --force` (candidates) and `embed --offers` (offers).
  The reverse rule is the same: every offer in the response and the profile
  must have current vectors. One stale offer falls the whole profile response
  back to `matching-1.1` with `semantic_status` and
  `semantic_blocker_offer_id`; an empty offer table reports `no_offers`.
- **Reverse direction**: `GET /profiles/{parse_id}/matches` ranks every stored
  offer for one profile. It calls the same `_score_pair` scorer as
  `/offers/{id}/matches`, so a pair's score and `breakdown` are identical in
  both directions; only the match item metadata differs (offer title/company/
  contract/location instead of candidate name/city/country). Ties break on
  matched-required count, then newest offer, then offer id.
- A missing required skill is reported in `required_missing` and lowers the
  score; it never disqualifies. Seniority, languages and education stay
  deterministic: a bi-encoder cannot see years, negation or the
  Java/JavaScript difference.

## 9. Inbox worker

- Poll interval and stability count come from config. A file is processed only
  after its size is identical across `STABLE_POLLS` polls (default 2).
- SHA-256 is the idempotency key. An existing hash is skipped and the duplicate
  file is moved to `processed/`.
- Processed files go to `processed/`; unreadable PDFs go to `failed/`. Files are
  renamed with a hash prefix on move.
- Empty/short text → `needs_review`; no parser row is created.
- Each document uses its own session and error boundary. One bad PDF never stops
  the loop, and failures always set `status=failed` plus an `error_code`
  (`invalid_pdf`, `encrypted_pdf`, `empty_file`, `EXTRACTION_FAILED`,
  `PARSE_FAILED`, …).
- `POST /documents` writes the upload into the inbox and calls the same pipeline.

The inbox/processed/failed folders stay on the host. Only the optional app
container mounts them (at `/data/...`).

### Email ingestion (`mail-fetch`)

Off by default (`MAIL_ENABLED=false`). When enabled, a small IMAP poller
copies CV attachments from one folder/label into `inbox/` as
`mail-<uid>-<name>.pdf`; the folder worker above then ingests them unchanged.
Running `python -m app.cli worker` starts the mail poller in its own thread
next to the inbox loop (own error boundary/backoff, so a hung mail server
cannot stall ingestion) — send mail to the labelled mailbox and it flows in
on the next poll with no extra commands. `python -m app.cli mail-fetch
--loop` remains available to run the poller as a standalone process.

Setup: use a **dedicated** mailbox (Gmail app password with 2-step
verification; test the login with `--dry-run` first), enable IMAP, and feed
candidate mail into a dedicated label (e.g. `CV`, via a Gmail filter) —
set `MAIL_FOLDER` to that label and never poll the whole inbox. The first
run seeds a baseline (records current UIDs, fetches nothing); pass
`--backfill` (optionally `--backfill-days N`) to ingest history instead.

Behavior details:

- Selection is by UID state in `data/mail/state.json` (folder +
  `UIDVALIDITY` + UIDs), not by `\Seen`: mail already opened in Gmail is
  still ingested, and `\Seen` is only set after a successful write. Mail is
  never moved or deleted. Re-downloads are absorbed by the pipeline's
  SHA-256 dedupe.
- PDFs are accepted by `%PDF-` magic under `MAX_UPLOAD_BYTES` and written
  atomically (hidden `.part` file + rename), so the worker never sees a
  half-written file. DOCX/ZIP/HEIC/unknown, oversize and inline parts are
  skipped with a reason; messages with no attachment are consumed.
- Images are **skipped by default** (`MAIL_ALLOW_IMAGES=false`): in a
  recruiting mailbox they are usually ID scans, diplomas or logos. When
  enabled, images are EXIF-rotated, pixel/size capped, converted to a
  byte-deterministic PDF and written only if the parsed result looks like a
  CV (name + skills/experiences) — tune that gate on real photographed CVs
  before enabling it. HEIC is unsupported in v1.
- Visibility: every run prints `written/skipped/failed` + reason counts;
  `mail-fetch --status` shows lifetime totals from `data/mail/status.json`
  plus `mail-*` files the pipeline later moved to `failed/` (encrypted or
  corrupt PDFs). Skips are audited one-per-line in `data/mail/skipped.jsonl`
  (sender/subject — local personal data, pruned after
  `MAIL_AUDIT_RETENTION_DAYS`); `last_error` stores sanitized codes only.
- A non-CV PDF that reaches the label (invoice, contract) still becomes a
  document — the label/filter is the guard. Its `mail-<uid>-` filename makes
  it findable and deletable via the existing document delete endpoint.

### Offer import (`scrape-offers` / `import-offer`)

CLI-only front doors into the existing offer pipeline: extracted text goes
through the same parser/storage as `POST /offers`, so scraped offers appear
in the Offers tab and match like manual ones. Matching and the frontend are
unchanged. Runs are one-off/manual (no poller daemon).

- `scrape-offers --source rekrute|marocannonces [--pages N] [--limit 20]
  [--dry-run]`: discovers offer links on the source's listing pages
  (Rekrute `p=1..N`; MarocAnnonces category pages), fetches each detail
  page, strips header/nav/footer/"similar offers" boilerplate
  (title zone + `<main>` content where present), saves the cleaned text to
  `data/offers_raw/<source>-<id>.txt`, and imports it. `--dry-run` lists the
  discovered URLs only. Requests are delayed ≥2 s (`--delay-seconds`,
  default `SCRAPE_DELAY_SECONDS`), use an identifiable User-Agent
  (`MyReCruTeR-ATS/1.0`), and time out / cap size
  (`SCRAPE_TIMEOUT_SECONDS`, `SCRAPE_MAX_BYTES`). One bad page never stops
  the batch; the run ends with `imported/duplicate/failed` + reason counts.
  Sites that block automated fetching (observed 403: emploi.ma,
  ma.indeed.com, stagiaires.ma) are not auto-discovered — import those ads
  manually with `import-offer`.
- `import-offer (--text TEXT | --text-file PATH | --url URL)`: manual path
  for LinkedIn/Stagiaires — paste the ad text, or fetch a public page.
  `--url` is HTTPS-only, restricted to an allowlist
  (`rekrute.com`, `marocannonces.com`, `stagiaires.ma`, `linkedin.com` +
  `www`), with the host
  resolved once, private/reserved IPs refused, the connection pinned to a
  validated IP, and every redirect re-validated. There is deliberately no
  URL-fetching API endpoint (SSRF surface stays CLI-only).
- Dedupe is the offer store's existing normalized-text hash: re-running a
  scrape or re-importing the same ad returns the existing row
  (`duplicate=…`). Cross-posted ads with different boilerplate will not
  dedupe by hash; delete the duplicate offer manually if needed.
- `data/offers_raw/` holds fetched third-party ad text: it is local runtime
  data (gitignored via `data/`) — never commit it. Check each site's terms
  before automating collection; LinkedIn ads are imported by pasting text,
  not by scraping.

## 10. Privacy map

Candidate PII exists in these places. **Delete must cover all of them.**

| Location | What it holds | Delete path |
|---|---|---|
| host `inbox/`, `processed/`, `failed/` | original PDFs, candidate names in filenames | `DELETE /documents/{id}` tombstones then unlinks the stored file; only files moved by the worker's last-resort handler (no document row) must be removed by the operator |
| `documents.original_filename`, `source_path` | filenames/paths (may contain names) | document row |
| `documents.sha256`, timestamps, status | pseudonymous metadata | document row |
| `text_extractions.text` | full CV text | `ON DELETE CASCADE` from document |
| `text_extractions.search_vector` | full-text stems derived from the CV text | cascade |
| `text_extractions.warnings` | warning codes only | cascade |
| `parses.cv` (JSONB) | structured CV of the latest parse | cascade |
| `parses.meta` | review paths, parser metadata | cascade |
| `chunks.text` | redacted section text (name/e-mail/phone/links replaced) | cascade |
| `chunks.embedding` | vectors of the redacted chunk text | cascade |
| Docker volume `ats-backend_pgdata` | all of the above | `docker compose down -v` destroys it |
| database/volume backups | a copy of all of the above | protect like the live data; same retention rules |
| `data/mail/state.json`, `status.json`, `skipped.jsonl` | processed UIDs, counters, sender/subject of skipped mail | delete the `data/mail/` folder; audit prunes after `MAIL_AUDIT_RETENTION_DAYS` |

`DELETE /documents/{id}` tombstones the managed file before the database
transaction. If the transaction fails, the file is restored. After a successful
commit the tombstone is unlinked. Database cascades remove text, parses and
chunks in the same transaction.

Logging rules: log ids, hashes, counts, durations, statuses and error codes.
Never log CV text, extracted values, or parser exception payloads. The pipeline
logs class names only; extraction warning codes are stored, not their content.
API error responses contain codes, not field values.

### Retention and purge

`RETENTION_DAYS=0` (default) disables deletion. A positive value enables:

```powershell
python -m app.cli purge --yes
python -m app.cli purge --days 30 --yes
```

The command deletes documents received before the cutoff, their files and all
cascaded rows. Without `--yes` it only prints the warning. `make purge` passes
`--yes`.

### Backup and restore

This project does **not** automate backups. If you add them, treat every dump as
personal data: encrypt it, restrict access, and apply the same retention window
as the live database. A delete cannot reach rows that already exist in a dump.

```powershell
# logical dump (contains text and parses), written inside the container first
docker compose exec -T db pg_dump -U ats -d ats_cv -Fc --file=/tmp/ats_cv.dump
docker compose cp db:/tmp/ats_cv.dump .

# restore into an empty database only
docker compose cp ats_cv.dump db:/tmp/ats_cv.dump
docker compose exec -T db createdb -U ats ats_cv_restore
docker compose exec -T db pg_restore -U ats -d ats_cv_restore /tmp/ats_cv.dump
```

The original PDFs live in `inbox/`, `processed/` and `failed/`; back them up
separately if they are needed. `docker compose down -v` permanently destroys the
database volume; use it only with `make db-reset` (confirmation prompt) or
deliberately.

## 11. Evaluation harness (separate)

```powershell
# synthetic: numbers are REGRESSION results only
python scripts/evaluate.py --folder <synthetic-pdfs> --kind synthetic `
  --ground-truth <synthetic-json> --extractor pymupdf_router --parser regex_basic

# real CVs: REAL_CV_DIR is read only by this script
$env:REAL_CV_DIR = "C:\path\to\real_cvs"
python scripts/evaluate.py --kind real --ground-truth <json-folder>
```

Behaviour:

- Synthetic output is labelled **REGRESSION (synthetic fixtures; not accuracy)**.
- Real output scores only CVs that have a ground-truth JSON and reports how many
  were scored. If none are labelled, it says so and reports only populated-field
  and needs-review rates.
- Only keys present in the ground truth are compared; new schema fields never
  count as errors.
- Benchmark compatibility aliases are applied for `identity.phone` and
  string-list `certifications`.
- The harness never prints CV values or extracted text.
- `--out` writes aggregate counts/rates only. Default output folders are ignored
  by git.

## 12. Tests

```powershell
python scripts/run_tests.py
# or
make test
```

Coverage includes:

- schema coercion with nulls, strings-for-lists, non-dict list items, numbers,
  wrong identity types, bad ISO dates, invalid CEFR values, legacy benchmark
  keys;
- interface/registry contract checks for every registered implementation;
- extractor: digital/scanned/garbled routing, OCR fallback, warning codes,
  stable error codes, two-column reading order;
- CLI re-extraction: one extraction/parse per document (old rows replaced),
  missing file, unknown document, invalid replacement file;
- ingestion: duplicate SHA, half-written file stability, bad PDF, empty text,
  one-bad-file isolation;
- API auth (API key, Basic, and fail-closed 503 when the secret is missing),
  docs flag (docs exempt only when enabled, data routes still 401, OpenAPI
  security scheme present), upload, status filters, reparse replacement,
  search filters and snippet, pagination;
- delete: no row remains in `documents`, `text_extractions`, `parses`,
  `chunks`, and the file is gone;
- migrations: pgvector extension, generated tsvector, required indexes,
  `vector(1024)`, `offer_chunks`;
- chunks: one per unit (including bullets), readable section text, no PII;
- embeddings: batch job fills `chunks.embedding` and `offer_chunks.embedding`,
  skips fresh rows, `force` and `limit` work, CLS pooling and the no-truncation
  guard are unit-tested without weights;
- semantic: offer units are deterministic, top-k mean, coverage clipping,
  changed units only are re-embedded, cascades remove chunks;
- matching: 1.1 fallback when embeddings are partial, 2.0 breakdown, and a
  missing required skill lowers a score without zeroing it.

The suite uses the **real PostgreSQL test database** (not SQLite) because it
relies on JSONB, GIN, generated tsvector and pgvector.

## 13. Pinned versions and assumptions

- Postgres image: **`pgvector/pgvector:pg17`** (PostgreSQL 17, pinned major tag;
  never `latest`).
- Embedding column dimension: **1024**, `BAAI/bge-m3` (dense CLS vector),
  filled by the separate `embed` job (L2-normalised, so cosine distance is a
  true cosine). `embedding/` still uses MiniLM 384-d and is marked legacy
  there; the two spaces are not comparable.
- Semantic calibration (`lo`/`hi` in `services.semantic`, weight 0.20) is
  provisional: `embedding/eval.py` is the tool that must fit it on held-out
  graded labels before 2.0 can be called an improvement.
- Full-text: combined **French + English** `to_tsvector` expression, queried with
  both `plainto_tsquery` configs.
- Status transitions are the ones listed in section 4. Empty/short text stops
  before parsing. Parser warnings that include any `needs_review` path set the
  document to `needs_review`.
- The extractor routes clean PDFs to PyMuPDF and scans/garbled layers to
  RapidOCR. OCR is local only (models are bundled with `rapidocr`); no network
  call is made during extraction. A scan that still yields fewer than 50
  characters reports `empty_or_short_text` and stops at `needs_review`.
- Uploads are processed synchronously in the request; the folder worker is a
  single poller. No queue system is used.
