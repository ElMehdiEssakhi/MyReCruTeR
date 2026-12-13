"""Minimal Ollama chat client + JSON extraction, vendored for the backend.

Adapted from ``llm_parse.ollama.OllamaClient`` (chat surface only) and
``llm_parse.parser.extract_json`` so the vendored hybrid parser needs no
repo-root imports. Standard library only.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import config


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


def prompt_style_for(model: str | None) -> str:
    """Prompt style for a model tag.

    ``"nuextract3"`` (chat with ``template`` roles) for NuExtract 3,
    ``"nuextract"`` (raw ``/api/generate`` extractor prompt) for NuExtract 1.x,
    ``"default"`` (chat with extraction rules) for everything else.
    """
    tag = (model or "").lower()
    if "nuextract3" in tag:
        return "nuextract3"
    if "nuextract" in tag:
        return "nuextract"
    return "default"


def extract_json(text: str) -> tuple[dict | list | None, str | None]:
    """Extract a JSON object or array from a model answer.

    Handles plain JSON, markdown code fences, leading/trailing prose, a common
    trailing-comma mistake, and a second JSON value appended after the first
    (``{...}\\n{...}``): the first complete value wins. Returns
    ``(payload, None)`` on success or ``(None, error)`` on failure.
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
            if isinstance(payload, (dict, list)):
                return payload, None
            last_error = f"expected an object, got {type(payload).__name__}"

    # Last resort: decode the first JSON value and ignore whatever follows it.
    starts = [index for index in (text.find("{"), text.find("[")) if index != -1]
    for index in sorted(starts):
        try:
            payload, _ = json.JSONDecoder().raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, (dict, list)):
            return payload, None
    return None, last_error


@dataclass
class ChatResponse:
    """One non-streaming chat completion."""

    content: str
    model: str
    latency_ms: float
    done_reason: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class OllamaChatClient:
    """Minimal stdlib client for Ollama's ``/api/chat`` endpoint."""

    model: str = config.DEFAULT_MODEL
    base_url: str = "http://localhost:11434"
    timeout: float = 300.0
    temperature: float = 0.0
    num_predict: int = 2048
    num_ctx: int = 8192
    think: bool | None = False

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def chat(
        self,
        messages: Iterable[dict],
        *,
        model: str | None = None,
        format_json: bool | None = True,
        format_schema: dict | None = None,
        think: bool | None = None,
    ) -> ChatResponse:
        model_name = model or self.model
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": list(messages),
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if format_schema is not None:
            # Ollama structured outputs: a JSON Schema object pins the shape.
            payload["format"] = format_schema
        elif format_json:
            payload["format"] = "json"
        effective_think = self.think if think is None else think
        if effective_think is not None:
            payload["think"] = effective_think

        request = urllib.request.Request(
            self._url("/api/chat"),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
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
            raise OllamaError(
                f"Ollama returned invalid JSON: {body[:500]}"
            ) from exc

        message = data.get("message") or {}
        return ChatResponse(
            content=message.get("content", ""),
            model=data.get("model", model_name),
            latency_ms=latency_ms,
            done_reason=data.get("done_reason", ""),
            raw=data,
        )
