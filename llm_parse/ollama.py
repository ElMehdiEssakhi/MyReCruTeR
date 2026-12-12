"""Minimal Ollama client for any locally installed model.

No third-party dependency: this module uses ``urllib`` from the standard
library. Ollama must be running locally:

    ollama serve
    ollama pull gemma3:1b            # or any other tag, e.g. nuextract:latest

The client only sends chat requests and returns the raw assistant message.
JSON extraction and validation live in ``llm_parse.parser``.

The model is not hardcoded: pass ``model=`` to the constructor, switch it at
runtime with :meth:`OllamaClient.use_model`, override it per request with
``chat(..., model=...)``, or leave it unset and let the client pick the first
model installed in Ollama.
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
    thinking: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class OllamaClient:
    """Small wrapper around the Ollama HTTP API.

    Parameters
    ----------
    model:
        Ollama model tag, for example ``"gemma3:1b"`` or ``"nuextract:latest"``.
        Leave it ``None`` to resolve the first installed model lazily (see
        :meth:`resolve_model`).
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
    stop:
        Extra stop sequences sent with every request, merged with the stops
        declared by the model's Modelfile. Without one, a completion model that
        does not emit its end-of-turn token keeps sampling until
        ``num_predict``; see :data:`llm_parse.prompts.NUEXTRACT_STOP`.
    """

    model: str | None = None
    base_url: str = "http://localhost:11434"
    timeout: float = 180.0
    temperature: float = 0.0
    num_ctx: int = 8192
    num_predict: int = 2048
    json_mode: bool = True
    think: bool | None = None
    stop: list[str] | None = None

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

    def available_models(self) -> list[str]:
        """Return the installed model tags (alias of :meth:`list_models`)."""
        return self.list_models()

    def resolve_model(self, model: str | None = None) -> str:
        """Return the tag to send to Ollama.

        Resolution order: the ``model`` argument, then ``self.model``, then the
        first model installed in Ollama. Raises :class:`OllamaError` when Ollama
        is unreachable or has no model installed.
        """
        chosen = (model or self.model or "").strip()
        if chosen:
            return chosen
        installed = self.list_models()
        if installed:
            return installed[0]
        raise OllamaError(
            "No model selected and none installed. Pull one first, e.g. "
            "`ollama pull gemma3:1b` or `ollama pull nuextract`."
        )

    def use_model(self, model: str) -> "OllamaClient":
        """Switch the model used by this client and return ``self``."""
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty Ollama tag")
        self.model = model.strip()
        return self

    def has_model(self, model: str | None = None) -> bool:
        """Return True if ``model`` (default: this client's model) is installed.

        Matching is prefix-based, so ``"nuextract"`` matches
        ``"nuextract:latest"``. With no model set anywhere, this only checks
        that at least one model is installed.
        """
        wanted = (model or self.model or "").strip()
        installed = self.list_models()
        if not wanted:
            return bool(installed)
        return any(
            name == wanted
            or name.startswith(wanted)
            or wanted.startswith(name + ":")
            for name in installed
        )

    def chat(
        self,
        messages: Iterable[dict],
        *,
        model: str | None = None,
        format_json: bool | None = None,
        schema: dict | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Send a non-streaming chat request and return the assistant text.

        ``model`` overrides the client's model for this call only; when omitted,
        the client resolves its own model (see :meth:`resolve_model`).

        ``schema`` is a JSON Schema dict. When given, Ollama constrains
        decoding to that schema and it takes precedence over ``format_json``.
        Schema-constrained decoding requires Ollama >= 0.5; older servers
        answer with HTTP 400, in which case call again without ``schema``.

        ``think`` toggles reasoning on thinking models (qwen3.5, deepseek-r1,
        ...). ``False`` skips the reasoning phase, which matters for extraction:
        a small thinking model can spend the whole ``num_predict`` budget on
        hidden reasoning and return empty ``content``. ``None`` keeps the Ollama
        default. Non-thinking models ignore the field.

        ``stop`` adds stop sequences for this call; they are merged with
        ``self.stop`` and with the model's Modelfile stops.
        """
        model_name = self.resolve_model(model)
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

        stops = list(self.stop or [])
        stops.extend(stop or [])
        if stops:
            payload["stop"] = list(dict.fromkeys(stops))

        effective_think = self.think if think is None else think
        if effective_think is not None:
            payload["think"] = effective_think

        started = time.perf_counter()
        raw = self._request("/api/chat", payload)
        latency_ms = (time.perf_counter() - started) * 1000

        message = raw.get("message") or {}
        return ChatResponse(
            content=message.get("content", ""),
            model=raw.get("model", model_name),
            latency_ms=latency_ms,
            done_reason=raw.get("done_reason", ""),
            prompt_eval_count=raw.get("prompt_eval_count"),
            eval_count=raw.get("eval_count"),
            format_used=format_used,
            thinking=message.get("thinking", "") or "",
            raw=raw,
        )
