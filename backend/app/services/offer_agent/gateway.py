"""Authenticated endpoint client and idempotent save gateway for the agent.

The agent saves through the existing manual-entry endpoint (``POST /offers``)
with the caller's credentials forwarded transiently in a context variable.
The auth header is never stored in graph state, checkpoints, or logs.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Protocol

import httpx
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.services.offers import (
    build_manual_offer,
    get_offer_by_hash,
    load_degree_rows,
    load_skill_dictionary,
)

logger = logging.getLogger(__name__)

_AUTH_HEADERS: ContextVar[dict[str, str] | None] = ContextVar(
    "offer_agent_auth_headers", default=None
)


def sanitize_auth_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Keep only the two auth headers the existing API understands."""
    result: dict[str, str] = {}
    if not headers:
        return result
    for name, value in headers.items():
        lower = name.lower()
        if lower == "x-api-key" and value:
            result["X-API-Key"] = value
        elif lower == "authorization" and value:
            result["Authorization"] = value
    return result


@contextmanager
def request_auth_context(headers: Mapping[str, str] | None) -> Iterator[None]:
    """Expose request auth headers to the save node without putting them in state."""
    token = _AUTH_HEADERS.set(sanitize_auth_headers(headers))
    try:
        yield
    finally:
        _AUTH_HEADERS.reset(token)


def current_auth_headers() -> dict[str, str]:
    return dict(_AUTH_HEADERS.get() or {})


class OfferEndpointError(RuntimeError):
    """Base error for the endpoint client."""


class OfferEndpointAmbiguous(OfferEndpointError):
    """The request may have reached the endpoint; its outcome is unknown."""


class OfferEndpointRateLimit(OfferEndpointError):
    """The endpoint returned HTTP 429."""


class OfferEndpointAuthError(OfferEndpointError):
    """The endpoint rejected the forwarded caller credentials."""


class OfferEndpointValidationError(OfferEndpointError):
    def __init__(self, message: str, fields: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fields = list(fields or [])


@dataclass
class OfferSaveOutcome:
    offer_id: str
    duplicate: bool = False


class OfferSaveError(RuntimeError):
    def __init__(self, message: str, fields: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fields = list(fields or [])


class OfferSaveValidationError(OfferSaveError):
    pass


class OfferSaveUnknownError(OfferSaveError):
    pass


class OfferGateway(Protocol):
    def create_offer(
        self,
        fields: Mapping[str, Any],
        status: str,
        auth_headers: Mapping[str, str],
    ) -> OfferSaveOutcome: ...


def parse_validation_detail(
    body_json: Any, body_text: str
) -> tuple[str, list[str]]:
    """Turn FastAPI/service 422 bodies into a message and failing field paths."""
    detail = body_json.get("detail") if isinstance(body_json, dict) else body_json
    if isinstance(detail, dict):
        message = str(
            detail.get("message")
            or detail.get("error")
            or "Offer validation failed."
        )
        fields: list[str] = []
        for part in message.split(";"):
            prefix, separator, _rest = part.strip().partition(":")
            if not separator:
                continue
            prefix = prefix.strip()
            if prefix and " " not in prefix and len(prefix) <= 100:
                if prefix not in fields:
                    fields.append(prefix)
        return message, fields
    if isinstance(detail, list):
        fields = []
        messages: list[str] = []
        for item in detail:
            if not isinstance(item, dict):
                continue
            location = item.get("loc")
            path: list[str] = []
            if isinstance(location, (list, tuple)):
                parts = [str(part) for part in location]
                if "fields" in parts:
                    path = parts[parts.index("fields") + 1 :]
                elif parts and parts[0] == "body":
                    path = parts[1:]
                else:
                    path = parts
            if path:
                name = ".".join(path)
                if name not in fields:
                    fields.append(name)
            message = str(item.get("msg") or "invalid value")
            messages.append(f"{'.'.join(path)}: {message}" if path else message)
        return ("; ".join(messages) or "Offer validation failed."), fields
    message = str(detail or body_text or "Offer validation failed.")
    return message, []


class HttpOfferEndpointClient:
    """Sync HTTP client for the existing ``POST /offers`` endpoint."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = settings.offer_agent_api_base_url.rstrip("/")
        self._timeout = settings.offer_agent_http_timeout_seconds
        self._transport = transport

    def post_offer(
        self,
        fields: Mapping[str, Any],
        status: str,
        auth_headers: Mapping[str, str],
    ) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            **sanitize_auth_headers(auth_headers),
        }
        try:
            with httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = client.post(
                    "/offers",
                    json={"fields": dict(fields), "status": status},
                    headers=headers,
                )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise OfferEndpointAmbiguous(
                "The offer endpoint did not answer (timeout or network error)."
            ) from None

        if response.status_code in (200, 201):
            try:
                payload = response.json()
            except ValueError:
                raise OfferEndpointAmbiguous(
                    "The offer endpoint returned an unreadable response."
                ) from None
            if not isinstance(payload, dict) or not payload.get("id"):
                raise OfferEndpointAmbiguous(
                    "The offer endpoint returned an incomplete response."
                )
            return payload
        if response.status_code == 422:
            try:
                body_json = response.json()
            except ValueError:
                body_json = None
            message, fields = parse_validation_detail(body_json, response.text)
            raise OfferEndpointValidationError(message, fields)
        if response.status_code == 429:
            raise OfferEndpointRateLimit("The offer endpoint is rate limiting requests.")
        if response.status_code >= 500:
            raise OfferEndpointAmbiguous(
                "The offer endpoint returned a server error."
            )
        if response.status_code in (401, 403):
            raise OfferEndpointAuthError(
                "The offer endpoint rejected the caller credentials."
            )
        raise OfferEndpointError(
            f"The offer endpoint returned HTTP {response.status_code}."
        )


def make_existing_offer_lookup(
    session_factory: sessionmaker,
) -> Callable[[Mapping[str, Any]], str | None]:
    """Read-only exact lookup by the endpoint's deterministic structured hash."""

    def lookup(fields: Mapping[str, Any]) -> str | None:
        with session_factory() as session:
            dictionary, _ = load_skill_dictionary(session)
            degree_rows = load_degree_rows(session)
            _offer, _meta, text_hash = build_manual_offer(
                dict(fields), dictionary=dictionary, degree_rows=degree_rows
            )
            existing = get_offer_by_hash(session, text_hash)
            return str(existing.id) if existing is not None else None

    return lookup


class OfferCreationGateway:
    """Idempotent save orchestration around the endpoint client.

    On an ambiguous failure (timeout/connection/5xx) it checks whether the
    deterministic structured offer already exists before retrying once. If the
    check cannot be completed it refuses to retry and reports ``unknown``.
    """

    def __init__(
        self,
        client: HttpOfferEndpointClient,
        *,
        lookup_existing: Callable[[Mapping[str, Any]], str | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        retry_delay_seconds: float = 0.0,
    ) -> None:
        self._client = client
        self._lookup_existing = lookup_existing
        self._sleep = sleep
        self._retry_delay = max(0.0, retry_delay_seconds)

    def _lookup_safely(
        self, fields: Mapping[str, Any]
    ) -> tuple[bool, str | None]:
        if self._lookup_existing is None:
            return False, None
        try:
            return True, self._lookup_existing(fields)
        except Exception:  # noqa: BLE001 - lookup failure becomes unknown
            logger.warning("offer_agent_lookup_failed")
            return False, None

    @staticmethod
    def _outcome(payload: dict[str, Any]) -> OfferSaveOutcome:
        return OfferSaveOutcome(
            offer_id=str(payload["id"]),
            duplicate=bool(payload.get("duplicate", False)),
        )

    @staticmethod
    def _map_exception(exc: OfferEndpointValidationError) -> OfferSaveValidationError:
        return OfferSaveValidationError(exc.message, exc.fields)

    def _reconcile_ambiguous(
        self,
        fields: Mapping[str, Any],
        status: str,
        auth_headers: Mapping[str, str],
        *,
        after_retry: bool,
    ) -> OfferSaveOutcome:
        if self._retry_delay:
            self._sleep(self._retry_delay)
        looked_up, existing_id = self._lookup_safely(fields)
        if not looked_up:
            raise OfferSaveUnknownError(
                "The save request timed out and I could not verify whether the "
                "offer exists. Status is unknown; check the offers list before trying again."
            )
        if existing_id:
            return OfferSaveOutcome(offer_id=existing_id, duplicate=True)
        if after_retry:
            raise OfferSaveUnknownError(
                "The save request timed out twice and the offer was not found. "
                "Status is unknown; check the offers list before trying again."
            )
        try:
            payload = self._client.post_offer(fields, status, auth_headers)
        except OfferEndpointAmbiguous:
            return self._reconcile_ambiguous(
                fields, status, auth_headers, after_retry=True
            )
        except OfferEndpointValidationError as exc:
            raise self._map_exception(exc) from None
        except OfferEndpointRateLimit as exc:
            raise OfferSaveError(
                "The offer endpoint is rate limiting requests; the offer was not saved."
            ) from exc
        except OfferEndpointAuthError as exc:
            raise OfferSaveError(str(exc)) from exc
        except OfferEndpointError as exc:
            raise OfferSaveError(str(exc)) from exc
        return self._outcome(payload)

    def create_offer(
        self,
        fields: Mapping[str, Any],
        status: str,
        auth_headers: Mapping[str, str],
    ) -> OfferSaveOutcome:
        try:
            payload = self._client.post_offer(fields, status, auth_headers)
            return self._outcome(payload)
        except OfferEndpointAmbiguous:
            return self._reconcile_ambiguous(
                fields, status, auth_headers, after_retry=False
            )
        except OfferEndpointRateLimit:
            if self._retry_delay:
                self._sleep(self._retry_delay)
            try:
                payload = self._client.post_offer(fields, status, auth_headers)
                return self._outcome(payload)
            except OfferEndpointRateLimit as exc:
                raise OfferSaveError(
                    "The offer endpoint is rate limiting requests; the offer was not saved."
                ) from exc
            except OfferEndpointAmbiguous:
                return self._reconcile_ambiguous(
                    fields, status, auth_headers, after_retry=False
                )
            except OfferEndpointValidationError as exc:
                raise self._map_exception(exc) from None
            except OfferEndpointAuthError as exc:
                raise OfferSaveError(str(exc)) from exc
            except OfferEndpointError as exc:
                raise OfferSaveError(str(exc)) from exc
        except OfferEndpointValidationError as exc:
            raise self._map_exception(exc) from None
        except OfferEndpointAuthError as exc:
            raise OfferSaveError(str(exc)) from exc
        except OfferEndpointError as exc:
            raise OfferSaveError(str(exc)) from exc
