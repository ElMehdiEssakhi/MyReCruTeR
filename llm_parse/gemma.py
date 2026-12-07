"""Minimal Ollama client for local Gemma models.

No third-party dependency: this module uses ``urllib`` from the standard
library. Ollama must be running locally:

    ollama serve
    ollama pull gemma3:1b

The client only sends chat requests and returns the raw assistant message.
JSON extraction and validation live in ``llm_parse.parser``.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


@dataclass
class ChatResponse:
    """One non-streaming chat completion."""

    content: str
    model: str
    latency_ms: float
    done_reason: str = ""
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    format_used: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class OllamaClient:
    """Small wrapper around the Ollama HTTP API.

    Parameters
    ----------
    model:
        Ollama model tag, for example ``"gemma3:1b"``.
    base_url:
        Ollama server, by default ``http://localhost:11434``.
    timeout:
        HTTP timeout in seconds. Local 1B generation can be slow on CPU.
    temperature:
        Generation temperature. ``0.0`` is intentional for extraction.
    num_ctx:
        Context window passed to Ollama.
    num_predict:
        Maximum generated tokens.
    json_mode:
        Send ``"format": "json"`` to Ollama. This constrains decoding to valid
        JSON, but not to our keys or types. Pass ``schema=`` to ``chat`` for
        schema-constrained decoding (Ollama >= 0.5); it takes precedence.
    """

    model: str = "gemma3:1b"
    base_url: str = "http://localhost:11434"
    timeout: float = 180.0
    temperature: float = 0.0
    num_ctx: int = 8192
    num_predict: int = 2048
    json_mode: bool = True

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(
            self._url(path),
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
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

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(
                f"Ollama returned invalid JSON: {body[:500]}"
            ) from exc

    def is_available(self) -> bool:
        """Return True if the Ollama server answers ``/api/tags``."""
        try:
            self._request("/api/tags")
            return True
        except OllamaError:
            return False

    def list_models(self) -> list[str]:
        """Return the model tags currently installed in Ollama."""
        payload = self._request("/api/tags")
        names: list[str] = []
        for item in payload.get("models", []):
            name = item.get("name") or item.get("model")
            if name:
                names.append(name)
        return sorted(set(names))

    def has_model(self) -> bool:
        """Return True if ``self.model`` (or a variant of it) is installed."""
        return any(
            name == self.model or name.startswith(self.model)
            for name in self.list_models()
        )

    def chat(
        self,
        messages: Iterable[dict],
        *,
        format_json: bool | None = None,
        schema: dict | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Send a non-streaming chat request and return the assistant text.

        ``schema`` is a JSON Schema dict. When given, Ollama constrains
        decoding to that schema and it takes precedence over ``format_json``.
        Schema-constrained decoding requires Ollama >= 0.5; older servers
        answer with HTTP 400, in which case call again without ``schema``.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if schema is not None:
            payload["format"] = schema
            format_used = "json_schema"
        else:
            if format_json is None:
                format_json = self.json_mode
            if format_json:
                payload["format"] = "json"
                format_used = "json"
            else:
                format_used = "none"
        if options:
            payload["options"].update(options)

        started = time.perf_counter()
        raw = self._request("/api/chat", payload)
        latency_ms = (time.perf_counter() - started) * 1000

        message = raw.get("message") or {}
        return ChatResponse(
            content=message.get("content", ""),
            model=raw.get("model", self.model),
            latency_ms=latency_ms,
            done_reason=raw.get("done_reason", ""),
            prompt_eval_count=raw.get("prompt_eval_count"),
            eval_count=raw.get("eval_count"),
            format_used=format_used,
            raw=raw,
        )
