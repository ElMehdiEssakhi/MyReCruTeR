"""Per-section LLM extraction through NuExtract raw prompts.

Only the complex sections are sent here (experience blocks, education when the
regex path fails, optionally certifications). Each call contains **only** the
section text and **only** that section's template from ``hybrid/templates/``.

Prompt shape (NuExtract raw mode)::

    <|input|>
    ### Template:
    { ... }
    ### Text:
    { section text }
    <|output|>

Ollama is called through ``/api/generate`` with ``raw=true, stream=false``,
``temperature=0``, ``stop=["<|end-output|>"]`` and ``num_predict=1024``. The
answer is read between ``<|output|>`` and ``<|end-output|>``, parsed as JSON,
validated by a Pydantic model, and retried once before the section is marked
for review.

No model is introduced: the default tag is the same ``nuextract:latest`` used
by ``llm_parse``.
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

from llm_parse.ollama import OllamaError
from llm_parse.parser import extract_json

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
        client: OllamaGenerateClient | None = None,
        *,
        model: str | None = None,
        template_dir: str | Path | None = None,
        full_parser=None,
    ) -> None:
        self.client = client or OllamaGenerateClient(model=model or config.DEFAULT_MODEL)
        if model:
            self.client.model = model
        self.model = self.client.model
        self.template_dir = template_dir
        self.full_parser = full_parser
        self.transcript: list[tuple[str, str]] = []

    def extract(self, template_name: str, text: str) -> ExtractionOutcome:
        """Call the model once (plus one retry) for a section block."""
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

        from llm_parse import OllamaClient, parse_text

        client = OllamaClient(
            model=self.model,
            base_url=self.client.base_url,
            timeout=self.client.timeout,
            think=False,
        )
        result = parse_text(
            text,
            client=client,
            model=self.model,
            prompt_style="nuextract",
        )
        return FullOutcome(
            data=result.data,
            calls=2 if result.repaired else 1,
            ok=bool(result.json_ok),
            raw=result.raw,
            error=result.error,
        )
