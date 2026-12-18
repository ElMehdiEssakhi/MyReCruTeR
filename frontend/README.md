# CV ATS test UI

Minimal, intentionally unstyled test UI for the FastAPI backend in `../backend`.
Vite + React + TypeScript + Tailwind, plain `fetch`, no router, no state library.
It is a debugging aid, not a product: tables, forms and JSON viewers only.

> **Contains real CV data. Local use only.** The banner is permanent. Nothing is
> logged to the console, there are no analytics, no external CDNs and no fonts
> fetched from the network.

## Run

```bash
cd frontend
npm i
npm run dev
```

Vite serves on <http://localhost:5173>.

```bash
cp .env.example .env      # adjust if your backend differs
npm run typecheck         # tsc --noEmit
npm run build
```

### Environment

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000` | backend base URL, no trailing slash |
| `VITE_API_KEY` | *(empty)* | sent as `X-API-Key`; copy `API_KEY` from `backend/.env` |

The backend's `.env` sets `AUTH_MODE=api_key`, so **every data route needs
`X-API-Key`**. There is no login screen: this is a local config value, not auth
UI. Vite inlines it into the bundle, so never put a production key here.

With an empty key, requests fail with the backend's real `401`/`503` body,
which the UI prints verbatim.

## CORS

The backend already ships a `CORSMiddleware` in `backend/app/api/main.py` that
allows `http://localhost:5173` and `http://127.0.0.1:5173`. It must stay
**after** the `protect_every_route` middleware is declared (`add_middleware`
prepends, so the CORS layer ends up outermost and answers the `OPTIONS`
preflight before the default-deny auth runs):

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

If the layer is missing or ordered before the auth middleware, preflight returns
`401` and the UI shows `NETWORK ERROR` — that means CORS, not a wrong URL.

## Tabs

1. **Upload** — multi-select files, one `POST /documents` per file (the route
   accepts a single `file` field). Per-file row: document id, status,
   `error_code`, `duplicate`, spinner and elapsed time. `GET /documents/{id}` is
   polled every 3 s until `parsed` / `needs_review` / `failed`. Note: the upload
   call is **synchronous** — the backend extracts and parses before responding —
   so polling is usually a no-op safety net.
2. **Documents** — table (filename, status badge, `error_code`, `received_at`,
   id), `status` filter, prev/next over `limit`/`offset`. Row click opens detail.
3. **Document detail** — status, `error_code`/`error_detail`, `source_path`,
   sha256, extraction metadata, parser name/version, `meta` (`needs_review`,
   `warnings`, `llm_calls`, `llm_model`, `fallback_used`, `sections_found`,
   `source_by_field`), collapsible `current_parse.cv` JSON tree, reparse button
   (parser list from `GET /meta/registries`), and **possible duplicates**
   (`GET /documents/{id}/duplicates`, matched on email/phone only, nothing
   merged).
4. **Profiles** — the full `GET /profiles` filter set (`country`, `city`,
   `min_exp_months`, `kind`, `skills` + `skills_mode`, `degree_level`,
   `language`, `min_cefr`, `q`, `page`, `page_size`), a row per profile (name,
   city, country + inferred marker, months, gap, degree levels, languages,
   skills, distance) and click-through to get detail. Filters apply on submit,
   not per keystroke.
5. **Profile detail** — every field of the selected row: ids, contact, city,
   `country_iso` (+ `country_inferred`), links, experience months, dates, gaps
   table, `quality` JSON tree, languages table, skills, `degree_levels`, plus an
   "open source document" jump. There is **no** `GET /profiles/{id}`, so this
   view states that it renders the list row and cannot re-fetch by id.
6. **Offers** — the **Draft offer with agent** panel chats with the HR offer
   agent (`POST /offers/agent/sessions`, `.../messages`, `.../approve`),
   displays its questions, missing fields and errors, renders every review
   field with its source (`from HR` / `generated — review` / `empty`), and
   requires explicit approval of the shown `draft_version` before saving;
   save status (`not_saved`/`saved`/`unknown`) and the saved `offer_id` are
   shown. Below it you can upload `.txt` ads or paste text
   (`POST /offers {"text": ...}`), create/edit an offer field by field with
   the structured manual form (`POST /offers {"fields": {...}, "status":
   "draft"|"published"}`, `PATCH /offers/{id}`), and browse the stored list
   filtered by `status` with edit/publish/delete and candidate matches from
   `GET /offers/{id}/matches`.
7. **Search** — disabled tab, labelled `not implemented` (offer matcher and
   shortlist/reject feedback are absent).

## Endpoints used

Taken from the generated `openapi.json` (`GET /openapi.json`; the spec itself is
exempt from auth when `DOCS_ENABLED=true`).

| Method | Path | Params used |
|---|---|---|
| `POST` | `/documents` | multipart `file` (one file per request) |
| `GET` | `/documents` | `status`, `limit`, `offset` |
| `GET` | `/documents/{document_id}` | — |
| `GET` | `/documents/{document_id}/duplicates` | — |
| `POST` | `/documents/{document_id}/reparse` | `parser` (optional) |
| `GET` | `/profiles` | all 11 query params below |
| `POST` | `/offers` | JSON `text` (parsed) or `fields` + `status` (manual) |
| `GET` | `/offers` | `status`, `limit`, `offset` |
| `GET` | `/offers/{offer_id}` | — |
| `PATCH` | `/offers/{offer_id}` | JSON `fields` and/or `status` |
| `DELETE` | `/offers/{offer_id}` | — |
| `GET` | `/offers/{offer_id}/matches` | `limit`, `offset`, `min_score` |
| `POST` | `/offers/agent/sessions` | — |
| `GET` | `/offers/agent/sessions/{thread_id}` | — |
| `POST` | `/offers/agent/sessions/{thread_id}/messages` | JSON `message` |
| `POST` | `/offers/agent/sessions/{thread_id}/approve` | JSON `draft_version` |
| `GET` | `/meta/registries` | — |

Every response is `type: object` in the OpenAPI document (the routes return
plain dicts, no `response_model`), so the TS types in `src/types.ts` are
hand-written from `backend/app/services/serialization.py`,
`backend/app/services/profiles.py`, `backend/app/schemas/cv.py`,
`backend/app/schemas/meta.py` and `backend/app/api/routes.py`.

### `GET /profiles` semantics

`services/profiles.py::search_profiles` is picky; the UI repeats these rules:

- `country` accepts a name or an ISO code (`Morocco`, `MA`).
- `city` is compared to the stored normalized `city_norm` (accent/case folded),
  so the response's `city` is that normalized value.
- `skills` are repeated query params (`?skills=a&skills=b`) and must be
  canonical names or aliases from the `skills` table; an unknown name yields
  **0 rows**, not an error.
- `language` is resolved from a **name** in French/English (`français`,
  `french`); an ISO code such as `fr` also yields 0 rows.
- `min_cefr` filters the stored CEFR levels (`A1`…`C2`).
- `q` only **reorders** the already-filtered rows by chunk-embedding distance.
  No chunk has an embedding in this database yet, so `q` currently changes
  nothing and every `distance` is `null`.
- Paging is `page` / `page_size` (unlike `/documents`, which uses
  `limit` / `offset`).

The row also carries `gaps` (jsonb: `start`, `end`, `months`), `quality` (jsonb;
currently `education_missing`, `dates_parsed_ratio`, `year_only_rule_used`) and
`degree_levels`, all rendered as returned. There is no per-profile endpoint, and
`profile_experiences` / `profile_education` text (job title, company,
institution) is not exposed by any HTTP route.

## Endpoints missing (UI disabled / omitted)

| Needed for | Endpoint | Status |
|---|---|---|
| raw extracted text panel | `GET /documents/{id}/text` (or `text` in detail) | **missing** — detail returns only extraction metadata |
| Profile detail by id | `GET /profiles/{id}` | **missing** — the list row is used instead |
| Offer search + score breakdown + buckets | `GET`/`POST /search` | **missing** |
| shortlist / reject / irrelevant | feedback endpoint | **missing** |
| experience/education rows of a profile | any route over `profile_experiences` / `profile_education` | **missing** |
| `DELETE` | `/documents/{id}` | exists in OpenAPI but not wired into this UI |

`GET /candidates/search` exists (city, `skills` + `skills_mode`, `languages`,
`q`, `page`, `page_size`) but it is not the offer matcher: it returns only
`document_id`, `parse_id`, `city`, `received_at` and a text snippet, with no
score components and no requirements. It is deliberately not exposed as a tab.

`GET /profiles` used to return each profile once per non-deleted document
(`items=4` for `total=2`) because `search_profiles` filtered on
`Document.deleted_at` without joining `Document`. That join was added in
`backend/app/services/profiles.py`, so `items` and `total` now agree.

## Behaviour rules

- Errors are printed verbatim: HTTP status, method, URL and the untouched
  response body (pretty-printed JSON when it parses).
- Nulls and empty strings render as `—`; empty arrays/objects are labelled
  `(empty …)`. Parsing gaps stay visible.
- No sorting, filtering, scoring or deduplication in the browser. Paging sends
  the API's own params: `limit`/`offset` for `/documents`, `page`/`page_size`
  for `/profiles`.
- No photo, age, gender or nationality fields are displayed. The frozen CV
  contract (`backend/app/schemas/cv.py`) does not even carry them.
- No `console.*` calls anywhere; CV content never leaves the page except in the
  requests above.

## Built vs skipped

Built, against real endpoints:

- `POST /documents` upload, `GET /documents` list + status filter + paging.
- `GET /documents/{id}` detail with the full `current_parse.cv` tree.
- `POST /documents/{id}/reparse` (parser list from `GET /meta/registries`).
- `GET /documents/{id}/duplicates`.
- `GET /profiles` with every query param the route accepts, and a read-only
  detail view rendered from the selected row.

Skipped, because the backend has no such route (disabled tab or no UI):

- Offer matcher and score breakdown (`GET`/`POST /search`), and relevance
  feedback (`shortlist` / `reject` / `irrelevant`).
- `GET /profiles/{id}`, and any route exposing `profile_experiences` /
  `profile_education` rows.
- Raw extracted text of a document.
- `DELETE /documents/{id}` — present in OpenAPI, left unwired on purpose so the
  test UI cannot destroy data by accident.
