"""Text -> CV JSON with a local Ollama model.

The pipeline is intentionally small:

    build prompt -> Ollama chat -> extract JSON -> sanitize -> from_dict

If the first answer is not valid JSON, one repair request is sent. The result
keeps the raw answer, latency, and any shape issues so the notebook can show
what actually happened.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from syntax.evaluate import evaluate
from syntax.schema import empty, from_dict

from .gemma import OllamaClient, OllamaError
from .prompts import CV_JSON_SCHEMA, build_messages, build_repair_messages

EXPECTED_KEYS = {
    "identity",
    "summary",
    "experiences",
    "education",
    "skills",
    "languages",
    "certifications",
}

IDENTITY_KEYS = ("full_name", "email", "phone", "city", "country")


@dataclass
class LLMParseResult:
    """One text -> JSON attempt."""

    data: dict
    raw: str
    model: str
    latency_ms: float
    json_ok: bool
    repaired: bool = False
    truncated: bool = False
    format_used: str = ""
    error: str | None = None
    issues: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def extract_json(text: str) -> tuple[dict | None, str | None]:
    """Extract a JSON object from a model answer.

    Handles plain JSON, markdown code fences, leading/trailing prose, and a
    common trailing-comma mistake. Returns ``(payload, None)`` on success or
    ``(None, error)`` on failure.
    """
    if not text or not text.strip():
        return None, "empty response"

    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1].strip())

    last_error = "no JSON object found"
    for candidate in candidates:
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        for attempt in (candidate, cleaned):
            try:
                payload = json.loads(attempt)
            except json.JSONDecodeError as exc:
                last_error = f"{exc.msg} at line {exc.lineno} column {exc.colno}"
                continue
            if isinstance(payload, dict):
                return payload, None
            last_error = f"expected an object, got {type(payload).__name__}"
    return None, last_error


def _string(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _string_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _dict_list(value, keys: tuple[str, ...], *, bullets: bool = False) -> list[dict]:
    """Coerce a list of objects, dropping rows that are entirely empty.

    A model that copies a placeholder row (``{"title": "", ...}``) must not
    create a phantom experience or education entry: an all-empty row is
    equivalent to "this section is absent" and is dropped here.
    """
    if not isinstance(value, list):
        return []
    rows: list[dict] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        row: dict = {}
        for key in keys:
            if bullets and key == "bullets":
                row[key] = _string_list(item.get(key))
            else:
                row[key] = _string(item.get(key))
        if any(row.values()):
            rows.append(row)
    return rows


def _count(value) -> int:
    return len(value) if isinstance(value, list) else 0


def _note_dropped(issues: list[str], name: str, raw, cleaned: list) -> None:
    dropped = _count(raw) - len(cleaned)
    if dropped > 0:
        issues.append(f"dropped {dropped} empty {name} row(s)")


def _sanitize(payload: dict) -> tuple[dict, list[str]]:
    """Coerce the model output into the expected shapes before from_dict."""
    issues: list[str] = []

    missing = sorted(EXPECTED_KEYS - set(payload))
    extra = sorted(set(payload) - EXPECTED_KEYS)
    if missing:
        issues.append("missing keys: " + ", ".join(missing))
    if extra:
        issues.append("extra keys ignored: " + ", ".join(extra))

    identity = payload.get("identity")
    if isinstance(identity, dict):
        identity = {
            key: _string(identity.get(key))
            for key in IDENTITY_KEYS
            if key in identity
        }
    else:
        if identity is not None:
            issues.append("identity is not an object")
        identity = {}

    experiences = _dict_list(
        payload.get("experiences"),
        ("title", "company", "start", "end", "bullets"),
        bullets=True,
    )
    education = _dict_list(
        payload.get("education"),
        ("degree", "institution", "start_year", "end_year"),
    )
    languages = _dict_list(
        payload.get("languages"),
        ("name", "level"),
    )

    _note_dropped(issues, "experience", payload.get("experiences"), experiences)
    _note_dropped(issues, "education", payload.get("education"), education)
    _note_dropped(issues, "language", payload.get("languages"), languages)

    if payload.get("experiences") is not None and not isinstance(payload.get("experiences"), list):
        issues.append("experiences is not an array")
    if payload.get("education") is not None and not isinstance(payload.get("education"), list):
        issues.append("education is not an array")
    if payload.get("languages") is not None and not isinstance(payload.get("languages"), list):
        issues.append("languages is not an array")
    if payload.get("skills") is not None and not isinstance(payload.get("skills"), list):
        issues.append("skills is not an array")
    if payload.get("certifications") is not None and not isinstance(payload.get("certifications"), list):
        issues.append("certifications is not an array")

    clean = {
        "identity": identity,
        "summary": _string(payload.get("summary")),
        "experiences": experiences,
        "education": education,
        "skills": _string_list(payload.get("skills")),
        "languages": languages,
        "certifications": _string_list(payload.get("certifications")),
    }
    return clean, issues


def parse_text(
    text: str,
    *,
    client: OllamaClient | None = None,
    model: str = "gemma3:1b",
    repair: bool = True,
    lang: str | None = None,
    json_schema: bool = False,
) -> LLMParseResult:
    """Send CV text to a local model and return the structured result.

    ``json_schema=True`` sends ``CV_JSON_SCHEMA`` as Ollama's ``format`` so
    decoding is constrained to the schema (Ollama >= 0.5). The default keeps
    the looser ``format="json"`` so the two can be compared on the same CV.
    """
    client = client or OllamaClient(model=model)
    messages = build_messages(text, lang=lang)
    schema = CV_JSON_SCHEMA if json_schema else None

    try:
        response = client.chat(messages, schema=schema)
    except OllamaError as exc:
        return LLMParseResult(
            data=empty(),
            raw="",
            model=client.model,
            latency_ms=0.0,
            json_ok=False,
            format_used=(
                "json_schema"
                if schema
                else ("json" if getattr(client, "json_mode", True) else "none")
            ),
            error=str(exc),
        )

    payload, error = extract_json(response.content)
    repaired = False
    truncated = response.done_reason == "length"
    format_used = response.format_used
    raw = response.content
    latency_ms = response.latency_ms
    model_name = response.model
    usage = {
        "prompt_eval_count": response.prompt_eval_count,
        "eval_count": response.eval_count,
        "done_reason": response.done_reason,
    }

    if payload is None and repair and not truncated:
        repaired = True
        try:
            repair_response = client.chat(
                build_repair_messages(
                    text, response.content, error or "invalid JSON"
                ),
                schema=schema,
            )
        except OllamaError as exc:
            return LLMParseResult(
                data=empty(),
                raw=response.content,
                model=model_name,
                latency_ms=latency_ms,
                json_ok=False,
                repaired=True,
                truncated=truncated,
                format_used=format_used,
                error=str(exc),
            )

        latency_ms += repair_response.latency_ms
        raw = repair_response.content
        model_name = repair_response.model
        truncated = truncated or repair_response.done_reason == "length"
        usage = {
            "prompt_eval_count": (
                (response.prompt_eval_count or 0)
                + (repair_response.prompt_eval_count or 0)
            ),
            "eval_count": (
                (response.eval_count or 0) + (repair_response.eval_count or 0)
            ),
            "done_reason": repair_response.done_reason,
        }
        payload, error = extract_json(raw)

    if payload is None:
        message = error or "invalid JSON"
        if truncated:
            message = (
                f"output truncated at num_predict={getattr(client, 'num_predict', '?')} "
                "(done_reason=length); raise num_predict or chunk the CV"
            )
        return LLMParseResult(
            data=empty(),
            raw=raw,
            model=model_name,
            latency_ms=latency_ms,
            json_ok=False,
            repaired=repaired,
            truncated=truncated,
            format_used=format_used,
            error=message,
            usage=usage,
        )

    clean, issues = _sanitize(payload)
    if truncated:
        issues.append("output hit num_predict; the JSON may be incomplete")
    try:
        data = from_dict(clean).to_dict()
    except Exception as exc:  # defensive: a 1B model can return odd shapes
        return LLMParseResult(
            data=empty(),
            raw=raw,
            model=model_name,
            latency_ms=latency_ms,
            json_ok=True,
            repaired=repaired,
            truncated=truncated,
            format_used=format_used,
            error=f"schema coercion failed: {exc}",
            issues=issues,
            usage=usage,
        )

    return LLMParseResult(
        data=data,
        raw=raw,
        model=model_name,
        latency_ms=latency_ms,
        json_ok=True,
        repaired=repaired,
        truncated=truncated,
        format_used=format_used,
        issues=issues,
        usage=usage,
    )


def parse_file(
    path: str | Path,
    *,
    client: OllamaClient | None = None,
    model: str = "gemma3:1b",
    repair: bool = True,
    lang: str | None = None,
    json_schema: bool = False,
) -> LLMParseResult:
    """Read a UTF-8 ``.txt`` file and parse it."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_text(
        text,
        client=client,
        model=model,
        repair=repair,
        lang=lang,
        json_schema=json_schema,
    )


def batch_parse(
    paths,
    *,
    client: OllamaClient | None = None,
    model: str = "gemma3:1b",
    repair: bool = True,
    lang: str | None = None,
    json_schema: bool = False,
) -> list[LLMParseResult]:
    """Parse several text files sequentially."""
    client = client or OllamaClient(model=model)
    return [
        parse_file(
            path,
            client=client,
            model=model,
            repair=repair,
            lang=lang,
            json_schema=json_schema,
        )
        for path in paths
    ]


def compare_to_rules(text: str) -> dict:
    """Return the rule-based ``syntax`` output for the same text."""
    from syntax import parse_document

    return parse_document(text).data


def score(gold: dict, data: dict) -> dict:
    """Score a prediction with the same evaluator as ``syntax.bench``."""
    return evaluate(gold, data)
