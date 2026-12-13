# hybrid

Regex-first CV parser. Headers are split with regex, simple fields are
extracted with regex, and **only** the complex sections are sent to the local
LLM — Gemma 3 chat by default (`gemma3:1b`), NuExtract still selectable.

The input contract is a clean text string (FR/EN, Moroccan formats). The output
contract is the same as `syntax` and `llm_parse`:

```text
identity{full_name,email,phone,city,country}
summary
experiences[{title,company,start,end,bullets[]}]
education[{degree,institution,start_year,end_year}]
skills[]
languages[{name,level}]
certifications[]
```

plus a `_meta` block:

```json
"_meta": {
  "sections_found": ["identity", "summary", "experience", "education", "skills"],
  "llm_calls": 2,
  "fallback_used": false,
  "needs_review": [],
  "source_by_field": {"full_name": "regex", "experiences": "llm", "...": "..."}
}
```

`hybrid/results/<run>/pred/<slug>/<cv>.json` can therefore be scored by the same
`syntax.evaluate.evaluate` function as the other two approaches.

## What is regex, what is LLM

| Part | How |
|---|---|
| Section headers | **regex** — short line, uppercase or Title Case, case/accent-insensitive alias match. Unknown uppercase headers go to `other`. |
| identity (email, phone, LinkedIn/GitHub, city) | **regex** over the whole text. Sidebars often push contact data to the bottom. |
| `full_name` | **regex** — first non-empty line of the identity block, 2–4 tokens, no digit, no `@`. Never asked from the LLM. |
| skills, languages | **regex** — split on newline/comma/bullet/`|`/`;`; language levels keep their raw string (`A2`, `natif`, `très bon niveau`). |
| certifications | **regex** by default (one cleaned line each). `--llm-certifications` opts into one LLM call. |
| summary | **regex** — the section text itself. No LLM call is needed for a verbatim summary. |
| education | **regex** when *every* entry is a one-line `year range + degree`; otherwise **LLM** (one call for the whole section, list template). |
| experiences | **LLM only**, one call per candidate block. Blocks are split on blank lines and date-led lines before the call, so dates cannot bleed between jobs. |
| fallback | **LLM** — fewer than 2 sections, or no `experience` section: the whole text goes through `llm_parse.parse_text` with the full CV template. |

Everything regex-related lives in [`config.py`](config.py): aliases, header
limits, contact patterns, known cities, list/level patterns, education pattern,
date patterns, LLM settings. No regex is scattered in the pipeline modules.

## Layout

```text
hybrid/
  config.py        # every regex, alias list and constant
  splitter.py      # text -> {canonical section: raw text}; fallback decision
  regex_fields.py  # identity, skills, languages, certifications, education, blocks
  llm_sections.py  # chat (/api/chat) or NuExtract raw calls, validation, retry
  postprocess.py   # date/list cleanup, dedupe, shared-schema coercion
  pipeline.py      # orchestration, merge, _meta
  bench.py         # batch runner + evaluation
  templates/       # experience.json, education.json, certifications.json, summary.json
  explore.ipynb    # step-by-step walkthrough (LLM cells off by default)
  tests/           # stdlib unittest, no Ollama needed
  README.md
```

## Usage

```python
from hybrid import parse

data = parse(open("cv.txt", encoding="utf-8").read())
print(data["identity"]["email"])
print(data["_meta"])
```

Regex-only (no Ollama, deterministic, for tests and quick audits):

```python
data = parse(text, use_llm=False)
```

Batch runner on the shared text cache used by `llm_parse.benchmark`:

```bash
python -m hybrid --no-llm                  # regex-only smoke test
python -m hybrid                           # gemma3:1b experience/education
python -m hybrid --limit 2 --model nuextract:latest   # raw extractor path
python -m hybrid --input cv_benchmark/data/pdfs --source pdf
```

The runner writes `report.md`, `details.json`, `pred/<slug>/<cv>.json` and
`raw/<slug>/<cv>.txt`, the same layout as `llm_parse/benchmark`. Scores come
from `syntax.evaluate`, so the columns are directly comparable with
`syntax.bench` and the LLM benchmark.

For a guided tour, open [`explore.ipynb`](explore.ipynb): splitter, regex
fields, experience blocks, one optional LLM call, the full pipeline, and
a regex-only score against the draft gold. Every model call is guarded by
`RUN_LLM = False`, and no output is stored in the notebook.

Tests (no model required):

```bash
python -m unittest discover -s hybrid/tests -v
```

## LLM setup

The default tag is `gemma3:1b` (chat model). NuExtract stays selectable with
`--model nuextract:latest`; the transport is chosen from the tag via
`llm_parse.prompts.prompt_style_for`:

- **chat (default)** — `/api/chat`, `stream=false`, `format="json"`,
  `temperature=0`. One system + one user message: extractor rules (only JSON,
  verbatim values, `""`/`[]` when absent), the section's expected JSON shape,
  and only that section's text. No extractor tokens are sent; Ollama applies
  Gemma's chat template.
- **NuExtract raw** — `/api/generate` with `raw=true`, `stream=false`,
  `temperature=0`, `stop=["<|end-output|>"]`. The prompt is the original
  extractor shape:

```text
<|input|>
### Template:
{ ...one section template... }
### Text:
{ ...only that section... }
<|output|>
```

```bash
ollama serve
ollama pull gemma3:1b      # default
ollama pull nuextract      # optional, raw path
```

The answer is parsed as JSON, validated with Pydantic, retried once (chat
retries are repair messages naming the error), and finally marked in
`_meta.needs_review` with the raw text kept in `_meta.review_raw`.

Experience blocks get two deterministic guards on either path: `title`,
`company`, `start` and `end` must appear verbatim in the block (a recased or
rewritten value fails the check, retries once, then goes to review), and
`bullets` are overwritten with the block's own dash/bullet lines split in
code — the model's bullets are never trusted.

Ollama is unreachable or the model is missing: the pipeline does not crash. The
regex fields are still produced, the complex fields are marked `needs_review`,
and `--no-llm` gives the exact offline subset.

## Fallback rule

The split is considered unreliable when:

- fewer than two header sections are detected, or
- the `experience` section is missing.

Then the whole text is sent to `llm_parse` with the full CV template
(`fallback_used=true`, `llm_calls` counts that call). Regex identity fields are
still overlaid because they are deterministic. Nothing is guessed from a broken
split. A CV with only education + skills therefore takes the fallback path even
though it has valid sections — that is the requested rule.

## Known failure cases

These are real limitations observed on `llm_parse/benchmark/texts` (the 5 real
CVs) and on the synthetic corpus:

1. **Wrapped headers.** OCR can break a header over two lines
   (`LOGICIELS ET` / `OUTILS MAÎTRISÉS`). Neither line matches an alias, so the
   skills section is missed. Aliases can be extended in `config.py`, but an
   arbitrarily wrapped label cannot be reconstructed.
2. **All-caps taglines / company names.** After the first known header, an
   uppercase unknown line is treated as an `other` header. A standalone
   `OCP GROUP` line inside experience can therefore truncate the section. The
   first lines of the document are protected (name/tagline), but not later
   content.
3. **Sidebar contact at the bottom.** The identity block is everything before
   the first header. CVs that start directly with `Profil` (e.g. `cv_003`) have
   no identity block, so `full_name` is empty and flagged. Email and phone are
   still found because they are searched in the whole text.
4. **City heuristic.** A known city on an address-like line wins over a city
   mentioned in a school name (`ENCG Settat`), but the list is finite and
   `Salé`/`sale` or a city absent from the list can be missed or misread.
5. **Strict education regex.** Wrapped entries (`2021-2022 : Master ...` on two
   lines) deliberately fail and go to the LLM. The regex path leaves
   `institution` empty: it refuses to guess where the degree ends.
6. **Experience block boundaries.** Date-led layouts split correctly and a
   title/company/date layout stays together, but a *title-first* layout with
   several jobs can still attach the next title to the previous block. Blank
   lines always split, which can fragment a job whose bullets are separated by
   a blank line.
7. **OCR damage.** `Niveau Al` (OCR for `A1`) is kept as `Al`; a LinkedIn URL
   broken across lines loses its tail; bullets and accents can be corrupted.
   The pipeline does not invent a CEFR mapping.
8. **Skills over-splitting.** Splitting on commas is requested and turns
   `Maîtrise du pack Microsoft office Word, Excel, Access` into three skills.
   A colon-led description can also leak non-skill tokens (`logos`, `affiches`).
9. **Certifications by line.** Wrapped certification text produces line
   fragments. Use `--llm-certifications` when this section matters.
10. **LLM failures.** After one retry, an invalid answer leaves the section
    empty with `needs_review` and the raw block in `review_raw`. A 1B-class
    chat answer is not guaranteed to be valid JSON or verbatim (a recased
    company name fails the verbatim check and retries once).
11. **No cross-check beyond experience.** Contact fields are regex-first in
    the fallback, but education is taken as the model returns it. A wrong
    degree/institution in the model answer is not detected. Experience
    title/company/start/end, by contrast, must appear verbatim in the block.

## Notes

- `_meta.links` stores LinkedIn/GitHub URLs: the shared schema has no URL field
  and adding one would break byte-for-byte comparison with the other folders.
- `source_by_field` names the origin of the value (`regex` or `llm`);
  `experiences` is always `llm`, even when the section ends up empty.
- `pydantic` is already present in the project lock file (transitive dependency);
  no dependency was added.
- The `syntax/`, `llm_parse/` and `cv_pipeline/` packages are imported, never
  modified.
