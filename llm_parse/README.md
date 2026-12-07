# llm_parse

Text -> CV JSON with a local Ollama model. **No PDF or image handling here.**
PDF routing, text extraction, and OCR stay in `cv_pipeline`; this folder only
takes a text string or a `.txt` file.

## Layout

```text
llm_parse/
  __init__.py       # exports
  gemma.py          # minimal Ollama client (stdlib only)
  prompts.py        # schema + system/user/repair prompts
  parser.py         # call -> extract JSON -> sanitize -> from_dict
  explore.ipynb     # step-by-step exploration and comparison
  README.md         # this file
```

## Prerequisites

Ollama must be running locally:

```bash
ollama serve
ollama pull gemma3:1b
```

No extra Python package is required. The client uses `urllib`.

## Quick start

```python
from llm_parse import OllamaClient, parse_text

client = OllamaClient(model="gemma3:1b")
result = parse_text(open("cv.txt", encoding="utf-8").read(), client=client)

print(result.json_ok, result.truncated, result.format_used)
print(result.error, result.issues)
print(result.data["identity"])
```

For a file:

```python
from llm_parse import parse_file
result = parse_file("cv.txt")
```

Schema-constrained decoding (Ollama >= 0.5) is behind a flag:

```python
result = parse_text(text, client=client, json_schema=True)
print(result.format_used)   # "json_schema"
```

Compare with the rule-based parser and score against a gold file:

```python
from llm_parse import compare_to_rules, score

rules = compare_to_rules(text)
print(score(gold, rules))
print(score(gold, result.data))
```

## Output contract

The contract is a real JSON Schema, `prompts.CV_JSON_SCHEMA`, not an example
object. It is the same shape as `syntax.schema`, and every key is `required`
with `additionalProperties: false`:

- `identity` — object with `full_name`, `email`, `phone`, `city`, `country`
- `summary` — string
- `experiences` — array of `{title, company, start, end, bullets[]}`
- `education` — array of `{degree, institution, start_year, end_year}`
- `skills` — array of strings
- `languages` — array of `{name, level}`
- `certifications` — array of strings

Absent values are `""` or `[]`. The schema fixes shape, not truth: it cannot
express "do not invent a company", so the prompt rules below still apply.

## Prompt rules

- JSON only; no markdown or explanation.
- The object must validate against the JSON Schema in the prompt.
- Never invent a value; use `""` or `[]` when absent.
- Keep the CV language and spelling.
- Dates are copied exactly as written (`2023-10`, `10/2023`, `Mars 2025`,
  `Présent`).
- One bullet per string, without the bullet glyph.
- Do not merge two experiences.
- Do not add data that is not in the text.

## Parsing and repair

`parse_text`:

1. Builds the prompt with `prompts.build_messages`.
2. Calls Ollama with `temperature=0` and `format="json"`, or with
   `format=CV_JSON_SCHEMA` when `json_schema=True`.
3. Extracts JSON from plain output, code fences, or surrounding prose.
4. Drops all-empty rows (a copied placeholder is not a phantom experience).
5. Sanitizes shapes and coerces through `syntax.schema.from_dict`.
6. If the first answer is invalid, sends one repair prompt and tries again.
7. Returns `LLMParseResult` with `data`, `raw`, `model`, `latency_ms`,
   `json_ok`, `repaired`, `truncated`, `format_used`, `error`, `issues`,
   `usage`.

If Ollama stops with `done_reason="length"` (the `num_predict` cap), the
result is marked `truncated=True`, the error names `num_predict`, and the
repair step is skipped because it would truncate the same way.

The raw answer is kept so the notebook can show exactly what the model
produced.

## Notebook

`explore.ipynb`:

1. Checks Ollama and the installed models.
2. Loads a cached `.txt` CV from `cv_benchmark/results/extracted/`.
3. Prints the prompt (now containing the JSON Schema).
4. Runs Gemma3:1b and shows raw + parsed JSON.
5. Compares per-field scores with the rule parser and the gold JSON.
6. A/B: `format="json"` vs `format=CV_JSON_SCHEMA` on the same CV.
7. Optional batch over a few text files.

Set `RUN_BATCH = True` or `RUN_AB = True` in the notebook to enable those
cells.

## Limitations

- Gemma3:1b is small; expect omissions and invented values even with a schema.
- `format="json"` guarantees syntax; `json_schema=True` guarantees shape too,
  but neither guarantees content.
- Schema-constrained decoding needs Ollama >= 0.5. Older servers return
  HTTP 400; call again with `json_schema=False`.
- The repair step is one retry, not a guarantee.
- Long CVs can exceed the context window; chunking is not implemented.
- No router integration yet: this is a standalone text -> JSON experiment.
- No caching, batching, or cost accounting; local inference is free but slow.

## Next steps

- A/B `json_schema=True` vs `False` on the 20-CV dev split; keep the winner.
- Evaluate on the 30 gold CVs and the 126 extracted texts.
- Add chunking for long CVs.
- Add a strict post-hoc validator (required keys, types, per-section counts).
- Feed the result into the routing design (`syntax/assess.py`) as the LLM
  fallback once the prompt and schema are stable.
