"""Per-section LLM extraction: Gemma chat by default, NuExtract selectable.

Only the complex sections are sent here (experience blocks, education when the
regex path fails, optionally certifications). Each call contains **only** the
section text and **only** that section's template from ``hybrid/templates/``.

The transport is chosen from the model tag (``llm_parse.prompts``
``prompt_style_for``):

- NuExtract tags keep the original raw path — ``/api/generate`` ``raw=true``
  with the ``<|input|> ### Template: … <|output|>`` extractor prompt.
- Every other tag (default ``gemma3:1b``) uses a chat request —
  ``/api/chat`` with system/user messages (``format="json"``). Gemma is a
  chat model: Ollama applies its chat template, so no extractor tokens are
  sent.

Either way the answer is parsed as JSON, validated by a Pydantic model, and
retried once before the section is marked for review. Experience answers get
one extra deterministic guard: ``title``/``company``/``start``/``end`` must
appear verbatim in the block (else retry, then review) and ``bullets`` are
overwritten with the block's own dash/bullet lines.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from llm_parse.ollama import OllamaClient, OllamaError
from llm_parse.parser import extract_json
from llm_parse.prompts import prompt_style_for

from . import config


# ---------------------------------------------------------------------------
# Validation schemas (one small template per section)
# ---------------------------------------------------------------------------
class ExperienceBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = ""
    company: str = ""
    start: str = ""
    end: str = ""
    bullets: list[str] = Field(default_factory=list)

    @field_validator("title", "company", "start", "end", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return "" if value is None else str(value)

    @field_validator("bullets", mode="before")
    @classmethod
    def _bullets(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [str(item).strip() for item in value
                    if item is not None and str(item).strip()]
        return []


class EducationBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    degree: str = ""
    institution: str = ""
    start_year: str = ""
    end_year: str = ""

    @field_validator("degree", "institution", "start_year", "end_year",
                     mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return "" if value is None else str(value)


class CertificationsPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    certifications: list[str] = Field(default_factory=list)

    @field_validator("certifications", mode="before")
    @classmethod
    def _items(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [str(item).strip() for item in value
                    if item is not None and str(item).strip()]
        return []


class SummaryPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    summary: str = ""

    @field_validator("summary", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_template(name: str, directory: str | Path | None = None) -> dict:
    """Load ``hybrid/templates/<name>.json`` (a NuExtract empty template)."""
    base = Path(directory) if directory else config.TEMPLATE_DIR
    path = base / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing LLM template: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_prompt(template: dict | list, text: str) -> str:
    """Exact NuExtract raw prompt used by the pipeline."""
    return (
        "<|input|>\n"
        "### Template:\n"
        f"{json.dumps(template, ensure_ascii=False, indent=2)}\n"
        "### Text:\n"
        f"{text.strip()}\n"
        "<|output|>"
    )


def output_body(raw: str) -> str:
    """Text after ``<|output|>`` and before ``<|end-output|>``."""
    body = raw or ""
    if config.OUTPUT_OPEN in body:
        body = body.split(config.OUTPUT_OPEN, 1)[1]
    if config.OUTPUT_CLOSE in body:
        body = body.split(config.OUTPUT_CLOSE, 1)[0]
    return body.strip()


# ---------------------------------------------------------------------------
# Chat prompt (Gemma and other chat models)
# ---------------------------------------------------------------------------
_CHAT_SYSTEM = """You are a CV information extractor.
Your only job is to convert the CV section text into one JSON object.

Rules:
- Return ONLY the JSON object. No markdown, no code fences, no explanation.
- Copy every value verbatim from the text: same words, same casing, same
  dates exactly as written.
- Never invent a value. If the text does not contain a value, use "" or [].
- Keep the original language and spelling of the CV.
- Do not merge two jobs or two degrees into one entry.
"""

_SECTION_INSTRUCTIONS = {
    "experience": "The text is ONE job/experience block. Return one object "
                  "with title, company, start, end and bullets.",
    "education": "The text is an education section. Return an object with "
                 "key \"education\" whose value is an array with one object "
                 "per degree (degree, institution, start_year, end_year).",
    "certifications": "Return an object with key \"certifications\" whose "
                      "value is an array of certification strings.",
    "summary": "Return an object with key \"summary\" whose value is the "
               "verbatim summary text.",
}


def _chat_shape(template_name: str, template: dict) -> dict:
    """Expected chat output shape; education/certifications need wrappers."""
    if template_name == "education":
        return {"education": [template]}
    return template


def build_messages(template_name: str, template: dict, text: str) -> list[dict]:
    """System + user chat messages for a general (chat) model."""
    shape = json.dumps(
        _chat_shape(template_name, template), ensure_ascii=False, indent=2
    )
    instruction = _SECTION_INSTRUCTIONS.get(template_name, "")
    user = (
        f"{instruction}\n\n"
        f"Expected JSON shape:\n{shape}\n\n"
        f'CV section text:\n"""\n{text.strip()}\n"""\n\n'
        "Return only the JSON object now. No markdown, no code fences, "
        "no explanation."
    )
    return [
        {"role": "system", "content": _CHAT_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_repair_messages(
    template_name: str, template: dict, text: str, previous: str, error: str
) -> list[dict]:
    """Chat repair request: previous bad answer + the error that failed it."""
    shape = json.dumps(
        _chat_shape(template_name, template), ensure_ascii=False, indent=2
    )
    user = (
        f"Expected JSON shape:\n{shape}\n\n"
        f'CV section text:\n"""\n{text.strip()}\n"""\n\n'
        "Your previous answer was rejected.\n"
        f"Error: {error}\n"
        "Previous answer:\n"
        f"{previous[:4000]}\n\n"
        "Return only a corrected JSON object matching the shape above. "
        "No markdown, no code fences, no explanation."
    )
    return [
        {"role": "system", "content": _CHAT_SYSTEM},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Experience guards: verbatim fields + bullets from the block itself
# ---------------------------------------------------------------------------
_VERBATIM_FIELDS = ("title", "company", "start", "end")


def experience_bullets(text: str) -> list[str]:
    """Dash/bullet lines of the block, prefix stripped, order preserved."""
    bullets: list[str] = []
    seen: set[str] = set()
    for line in (text or "").splitlines():
        stripped = config.BULLET_PREFIX_RE.sub("", line).strip()
        if stripped == line.strip():
            continue  # not a bullet line: nothing was stripped
        if stripped and stripped not in seen:
            seen.add(stripped)
            bullets.append(stripped)
    return bullets


def verbatim_mismatches(row: dict, text: str) -> list[str]:
    """Fields whose non-empty value does not appear verbatim in the block."""
    bad: list[str] = []
    for field_name in _VERBATIM_FIELDS:
        value = str(row.get(field_name) or "").strip()
        if value and value not in (text or ""):
            bad.append(field_name)
    return bad


def apply_experience_guards(validated, text: str):
    """Check verbatim fields, then overwrite bullets from the block.

    Returns ``(validated, None)`` on success or ``(None, error)`` when any row
    has a non-verbatim title/company/start/end.
    """
    rows = validated if isinstance(validated, list) else [validated]
    bad: list[str] = []
    for row in rows:
        if isinstance(row, dict):
            bad.extend(verbatim_mismatches(row, text))
    if bad:
        return None, (
            "verbatim mismatch: " + ", ".join(sorted(set(bad)))
            + " not found verbatim in the block"
        )
    bullets = experience_bullets(text)
    for row in rows:
        if isinstance(row, dict):
            row["bullets"] = list(bullets)
    return validated, None


# ---------------------------------------------------------------------------
# Ollama /api/generate client (raw completion, not chat)
# ---------------------------------------------------------------------------
@dataclass
class GenerateResponse:
    content: str
    model: str
    latency_ms: float
    done_reason: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class OllamaGenerateClient:
    """Minimal stdlib client for Ollama's completion endpoint."""

    model: str = config.DEFAULT_MODEL
    base_url: str = config.OLLAMA_BASE_URL
    timeout: float = config.LLM_TIMEOUT
    temperature: float = config.LLM_TEMPERATURE
    num_predict: int = config.LLM_NUM_PREDICT
    num_ctx: int = config.LLM_NUM_CTX
    stop: tuple[str, ...] = config.LLM_STOP

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def generate(self, prompt: str, *, model: str | None = None) -> GenerateResponse:
        payload = {
            "model": model or self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
            "stop": list(self.stop),
        }
        request = urllib.request.Request(
            self._url("/api/generate"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Accept": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. "
                f"Is `ollama serve` running? ({exc})"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid JSON: {body[:500]}") from exc

        return GenerateResponse(
            content=data.get("response", ""),
            model=data.get("model", payload["model"]),
            latency_ms=latency_ms,
            done_reason=data.get("done_reason", ""),
            raw=data,
        )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
@dataclass
class ExtractionOutcome:
    ok: bool
    payload: dict | list | None = None
    raw: str = ""
    body: str = ""
    error: str | None = None
    calls: int = 0
    latency_ms: float = 0.0
    model: str = ""


@dataclass
class FullOutcome:
    """Whole-CV fallback result (same shape as ``llm_parse`` data)."""

    data: dict
    calls: int = 0
    ok: bool = False
    raw: str = ""
    error: str | None = None


def _unwrap(payload: Any, key: str) -> Any:
    if isinstance(payload, dict) and set(payload) == {key}:
        return payload[key]
    return payload


def validate_payload(template_name: str, payload: Any) -> dict | list:
    """Validate one model answer against the template's Pydantic schema."""
    if template_name == "experience":
        data = _unwrap(payload, "experience")
        if isinstance(data, list):
            return [ExperienceBlock.model_validate(item).model_dump()
                    for item in data]
        return ExperienceBlock.model_validate(data).model_dump()

    if template_name == "education":
        data = _unwrap(payload, "education")
        if isinstance(data, list):
            return [EducationBlock.model_validate(item).model_dump()
                    for item in data]
        return EducationBlock.model_validate(data).model_dump()

    if template_name == "certifications":
        data = _unwrap(payload, "certifications")
        if isinstance(data, str):
            return [data.strip()] if data.strip() else []
        if isinstance(data, list):
            return [str(item).strip() for item in data
                    if item is not None and str(item).strip()]
        return CertificationsPayload.model_validate(data).model_dump()[
            "certifications"]

    if template_name == "summary":
        data = _unwrap(payload, "summary")
        if isinstance(data, str):
            data = {"summary": data}
        if isinstance(data, list):
            data = data[0] if data and isinstance(data[0], dict) else {}
        return SummaryPayload.model_validate(data).model_dump()

    raise ValueError(f"unknown template: {template_name}")


class SectionLLM:
    """One small prompt per section, one call per experience block."""

    def __init__(
        self,
        client=None,
        *,
        model: str | None = None,
        template_dir: str | Path | None = None,
        full_parser=None,
        prompt_style: str | None = None,
    ) -> None:
        # A supplied client decides the style by its surface (``generate`` =
        # raw NuExtract path, ``chat`` = chat path), so existing fakes keep
        # working. Without a client, the style comes from the model tag.
        if prompt_style is not None:
            self.style = prompt_style
        elif client is not None:
            self.style = "nuextract" if hasattr(client, "generate") else "default"
        else:
            self.style = prompt_style_for(model or config.DEFAULT_MODEL)
        if client is None:
            effective = model or config.DEFAULT_MODEL
            if self.style == "nuextract":
                client = OllamaGenerateClient(model=effective)
            else:
                client = OllamaClient(
                    model=effective,
                    base_url=config.OLLAMA_BASE_URL,
                    timeout=config.LLM_TIMEOUT,
                    temperature=config.LLM_TEMPERATURE,
                    num_ctx=config.LLM_NUM_CTX,
                    num_predict=config.LLM_NUM_PREDICT,
                    think=False,
                )
        if model:
            client.model = model
        self.client = client
        self.model = getattr(client, "model", None) or model or config.DEFAULT_MODEL
        self.template_dir = template_dir
        self.full_parser = full_parser
        self.transcript: list[tuple[str, str]] = []

    def extract(self, template_name: str, text: str) -> ExtractionOutcome:
        """Call the model once (plus one retry) for a section block."""
        if self.style == "nuextract":
            return self._extract_raw(template_name, text)
        return self._extract_chat(template_name, text)

    def _extract_raw(self, template_name: str, text: str) -> ExtractionOutcome:
        template = load_template(template_name, self.template_dir)
        prompt_template: dict | list = template
        # Education is a list of entries: wrap the object template once so a
        # single call can return every degree.
        if template_name == "education":
            prompt_template = [template]
        prompt = build_prompt(prompt_template, text)

        calls = 0
        latency = 0.0
        model = self.model
        last_raw = ""
        last_body = ""
        last_error: str | None = None

        for _ in range(2):
            calls += 1
            try:
                response = self.client.generate(prompt)
            except OllamaError as exc:
                return ExtractionOutcome(
                    ok=False, raw=last_raw, body=last_body, error=str(exc),
                    calls=calls, latency_ms=latency, model=model,
                )
            latency += response.latency_ms
            model = response.model or model
            last_raw = response.content
            last_body = output_body(last_raw)
            self.transcript.append((template_name, last_body))

            payload, error = extract_json(last_body)
            if payload is None:
                last_error = f"invalid JSON: {error or 'empty answer'}"
                continue
            try:
                validated = validate_payload(template_name, payload)
            except (ValidationError, ValueError) as exc:
                last_error = f"schema validation failed: {exc}"
                continue
            if template_name == "experience":
                validated, guard_error = apply_experience_guards(validated, text)
                if guard_error:
                    last_error = guard_error
                    continue
            return ExtractionOutcome(
                ok=True, payload=validated, raw=last_raw, body=last_body,
                error=None, calls=calls, latency_ms=latency, model=model,
            )

        return ExtractionOutcome(
            ok=False, raw=last_raw, body=last_body,
            error=last_error or "invalid JSON", calls=calls,
            latency_ms=latency, model=model,
        )

    def _extract_chat(self, template_name: str, text: str) -> ExtractionOutcome:
        template = load_template(template_name, self.template_dir)
        messages = build_messages(template_name, template, text)

        calls = 0
        latency = 0.0
        model = self.model
        last_raw = ""
        last_body = ""
        last_error: str | None = None

        for _ in range(2):
            calls += 1
            try:
                response = self.client.chat(messages, format_json=True)
            except OllamaError as exc:
                return ExtractionOutcome(
                    ok=False, raw=last_raw, body=last_body, error=str(exc),
                    calls=calls, latency_ms=latency, model=model,
                )
            latency += response.latency_ms
            model = response.model or model
            last_raw = response.content
            last_body = last_raw.strip()
            self.transcript.append((template_name, last_body))

            payload, error = extract_json(last_body)
            if payload is None:
                last_error = f"invalid JSON: {error or 'empty answer'}"
                messages = build_repair_messages(
                    template_name, template, text, last_raw, last_error
                )
                continue
            try:
                validated = validate_payload(template_name, payload)
            except (ValidationError, ValueError) as exc:
                last_error = f"schema validation failed: {exc}"
                messages = build_repair_messages(
                    template_name, template, text, last_raw, last_error
                )
                continue
            if template_name == "experience":
                validated, guard_error = apply_experience_guards(validated, text)
                if guard_error:
                    last_error = guard_error
                    messages = build_repair_messages(
                        template_name, template, text, last_raw, last_error
                    )
                    continue
            return ExtractionOutcome(
                ok=True, payload=validated, raw=last_raw, body=last_body,
                error=None, calls=calls, latency_ms=latency, model=model,
            )

        return ExtractionOutcome(
            ok=False, raw=last_raw, body=last_body,
            error=last_error or "invalid JSON", calls=calls,
            latency_ms=latency, model=model,
        )

    def extract_full(self, text: str) -> FullOutcome:
        """Whole-CV fallback: delegate to ``llm_parse`` (same model/setup)."""
        if self.full_parser is not None:
            return self.full_parser(text)

        from llm_parse import parse_text

        client = OllamaClient(
            model=self.model,
            base_url=getattr(self.client, "base_url", config.OLLAMA_BASE_URL),
            timeout=getattr(self.client, "timeout", config.LLM_TIMEOUT),
            think=False,
        )
        result = parse_text(
            text,
            client=client,
            model=self.model,
            prompt_style="nuextract" if self.style == "nuextract" else "default",
        )
        return FullOutcome(
            data=result.data,
            calls=2 if result.repaired else 1,
            ok=bool(result.json_ok),
            raw=result.raw,
            error=result.error,
        )
