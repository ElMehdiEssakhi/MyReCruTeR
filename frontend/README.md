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

## CORS (required once)

The backend has **no CORS middleware**, so the browser blocks requests from
`localhost:5173` — and its default-deny auth middleware would reject the
`OPTIONS` preflight anyway. Add this to `backend/app/api/main.py`, inside
`create_app`, **after** the `protect_every_route` middleware is declared
(`add_middleware` prepends, so the CORS layer ends up outermost and answers
preflight before auth):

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

This repo's `frontend/` does not patch the backend; if CORS blocks you, the UI
shows `NETWORK ERROR` and this snippet is the fix.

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
   (parser list from `GET /meta/registries`), and a disabled "possible
   duplicates" button.
4. **Profiles** — disabled tab, labelled `not implemented`.
6. **Search** — disabled tab, labelled `not implemented`.

## Endpoints used

Taken from the generated `openapi.json` (`GET /openapi.json`; the spec itself is
exempt from auth when `DOCS_ENABLED=true`).

| Method | Path | Params used |
|---|---|---|
| `POST` | `/documents` | multipart `file` (one file per request) |
| `GET` | `/documents` | `status`, `limit`, `offset` |
| `GET` | `/documents/{document_id}` | — |
| `POST` | `/documents/{document_id}/reparse` | `parser` (optional) |
| `GET` | `/meta/registries` | — |

Every response is `type: object` in the OpenAPI document (the routes return
plain dicts, no `response_model`), so the TS types in `src/types.ts` are
hand-written from `backend/app/services/serialization.py`,
`backend/app/schemas/cv.py`, `backend/app/schemas/meta.py` and
`backend/app/api/routes.py`.

## Endpoints missing (UI disabled / omitted)

| Needed for | Endpoint | Status |
|---|---|---|
| raw extracted text panel | `GET /documents/{id}/text` (or `text` in detail) | **missing** — detail returns only extraction metadata |
| "possible duplicates" button | `GET /documents/{id}/duplicates` | **missing** — `profiles.email`/`phone_e164` are indexed, but no route |
| Profiles list (country, city, `min_exp_months`, kind, skills, degree, language + CEFR) | `GET /profiles` | **missing** — `profiles`/`profile_*` tables and `services/normalize.py` exist; no HTTP route |
| Profile detail (normalized fields, dates, gaps, quality) | `GET /profiles/{id}` | **missing** |
| Offer search + score breakdown + buckets | `GET`/`POST /search` | **missing** |
| shortlist / reject / irrelevant | feedback endpoint | **missing** |
| `DELETE` | `/documents/{id}` | exists in OpenAPI but not wired into this UI |

`GET /candidates/search` exists (city, `skills` + `skills_mode`, `languages`,
`q`, `page`, `page_size`) but it is not the offer matcher: it returns only
`document_id`, `parse_id`, `city`, `received_at` and a text snippet, with no
score components and no requirements. It is deliberately not exposed as a tab.

## Behaviour rules

- Errors are printed verbatim: HTTP status, method, URL and the untouched
  response body (pretty-printed JSON when it parses).
- Nulls and empty strings render as `—`; empty arrays/objects are labelled
  `(empty …)`. Parsing gaps stay visible.
- No sorting, filtering, scoring or deduplication in the browser. Paging sends
  the API's own `limit`/`offset`.
- No photo, age, gender or nationality fields are displayed. The frozen CV
  contract (`backend/app/schemas/cv.py`) does not even carry them.
- No `console.*` calls anywhere; CV content never leaves the page except in the
  requests above.
