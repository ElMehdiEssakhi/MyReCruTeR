"""Session service: Postgres checkpoints, graph invocation and API views."""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.services.offer_agent.drafting import build_review
from app.services.offer_agent.gateway import (
    HttpOfferEndpointClient,
    OfferCreationGateway,
    OfferGateway,
    make_existing_offer_lookup,
    request_auth_context,
)
from app.services.offer_agent.graph import (
    OfferAgentState,
    build_offer_agent_graph,
)
from app.services.offer_agent.llm import (
    OfferAgentConfigError,
    OfferAgentLLM,
    build_offer_agent_llm,
)

_SETUP_LOCK = threading.Lock()
_SETUP_DONE: set[str] = set()

RECURSION_LIMIT = 30


class OfferAgentStateError(RuntimeError):
    """The session cannot accept this action in its current state."""


class StaleApprovalError(RuntimeError):
    """Approval does not match the currently pending draft version."""


class _LazyOfferLLM:
    """Build the configured model only when a message actually needs it."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._instance: OfferAgentLLM | None = None

    def invoke_with_tools(self, messages, tools):
        if self._instance is None:
            self._instance = build_offer_agent_llm(self._settings)
        return self._instance.invoke_with_tools(messages, tools)


def libpq_connection_string(database_url: str) -> str:
    """Convert the SQLAlchemy URL to a psycopg/libpq connection string."""
    url = make_url(database_url)
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


@contextmanager
def postgres_checkpointer(database_url: str) -> Iterator[PostgresSaver]:
    """Open a Postgres checkpointer connection and ensure its tables exist."""
    conninfo = libpq_connection_string(database_url)
    with PostgresSaver.from_conn_string(conninfo) as saver:
        if conninfo not in _SETUP_DONE:
            with _SETUP_LOCK:
                if conninfo not in _SETUP_DONE:
                    saver.setup()
                    _SETUP_DONE.add(conninfo)
        yield saver


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content or "")


def _serialize_messages(messages: list[AnyMessage]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        content = _content_text(message.content).strip()
        if not content:
            continue
        result.append({"role": role, "content": content})
    return result


def build_session_response(
    thread_id: str,
    values: Mapping[str, Any],
    interrupts: tuple[Any, ...] = (),
) -> dict[str, Any]:
    review: dict[str, Any] | None = None
    for item in interrupts:
        payload = getattr(item, "value", None)
        if isinstance(payload, dict) and "fields" in payload:
            review = payload
            break
    draft = values.get("draft")
    normalized = build_review(
        draft if isinstance(draft, dict) else None,
        values.get("field_sources") if isinstance(values.get("field_sources"), dict) else None,
        values.get("generated_fields") if isinstance(values.get("generated_fields"), list) else None,
        int(values.get("draft_version") or 0),
        str(values.get("offer_status") or "published"),
    )
    phase = str(values.get("phase") or "collecting")
    if review is None and phase == "awaiting_approval" and isinstance(draft, dict):
        review = normalized
    return {
        "thread_id": thread_id,
        "initialized": bool(values),
        "status": str(values.get("save_status") or "not_saved"),
        "phase": phase,
        "draft_version": normalized["draft_version"],
        "fields": normalized["fields"] if isinstance(draft, dict) else None,
        "field_sources": normalized["field_sources"] if isinstance(draft, dict) else {},
        "generated_fields": normalized["generated_fields"],
        "review": review,
        "offer_id": values.get("offer_id"),
        "duplicate": bool(values.get("save_duplicate", False)),
        "error": values.get("last_error"),
        "error_fields": list(values.get("error_fields") or []),
        "missing_fields": list(values.get("missing_fields") or []),
        "messages": _serialize_messages(list(values.get("messages") or [])),
    }


class OfferAgentService:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker,
        *,
        llm: OfferAgentLLM | None = None,
        gateway: OfferGateway | None = None,
        checkpointer_factory: Callable[[], Any] | None = None,
        max_tool_steps: int | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._llm = llm or _LazyOfferLLM(settings)
        self._max_tool_steps = max_tool_steps
        if gateway is None:
            client = HttpOfferEndpointClient(settings)
            gateway = OfferCreationGateway(
                client,
                lookup_existing=make_existing_offer_lookup(session_factory),
                retry_delay_seconds=settings.offer_agent_retry_delay_seconds,
            )
        self._gateway = gateway
        self._checkpointer_factory = checkpointer_factory

    @contextmanager
    def _checkpointer(self) -> Iterator[BaseCheckpointSaver]:
        if self._checkpointer_factory is not None:
            with self._checkpointer_factory() as saver:
                yield saver
            return
        with postgres_checkpointer(self._settings.database_url) as saver:
            yield saver

    def _graph(self, checkpointer: BaseCheckpointSaver):
        return build_offer_agent_graph(
            llm=self._llm,
            gateway=self._gateway,
            checkpointer=checkpointer,
            settings=self._settings,
            max_tool_steps=self._max_tool_steps,
        )

    def new_thread_id(self) -> str:
        return str(uuid.uuid4())

    def create_session(self) -> dict[str, Any]:
        """Reserve a new thread id; checkpoints appear on the first message."""
        thread_id = self.new_thread_id()
        return build_session_response(thread_id, {})

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }

    def get_session(self, thread_id: str) -> dict[str, Any]:
        with self._checkpointer() as checkpointer:
            graph = self._graph(checkpointer)
            snapshot = graph.get_state(self._config(thread_id))
            return build_session_response(
                thread_id,
                snapshot.values or {},
                tuple(snapshot.interrupts or ()),
            )

    def send_message(
        self,
        thread_id: str,
        message: str,
        auth_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        text = message.strip()
        if not text:
            raise OfferAgentStateError("Message cannot be empty.")
        with self._checkpointer() as checkpointer:
            graph = self._graph(checkpointer)
            config = self._config(thread_id)
            snapshot = graph.get_state(config)
            values = snapshot.values or {}
            if values.get("save_status") in {"saved", "unknown"}:
                raise OfferAgentStateError(
                    "This session is already finished (saved or unknown). "
                    "Start a new session."
                )
            with request_auth_context(auth_headers):
                if snapshot.interrupts:
                    graph.invoke(
                        Command(resume={"action": "revise", "message": text}),
                        config=config,
                    )
                else:
                    graph.invoke(
                        {
                            "messages": [HumanMessage(content=text)],
                            "offer_status": "published",
                            "phase": "collecting",
                            "tool_steps": 0,
                            "invalid_attempts": 0,
                            "missing_fields": [],
                            "last_error": None,
                            "error_fields": [],
                            "last_decision": None,
                        },
                        config=config,
                    )
            final = graph.get_state(config)
            return build_session_response(
                thread_id,
                final.values or {},
                tuple(final.interrupts or ()),
            )

    def approve(
        self,
        thread_id: str,
        draft_version: int,
        auth_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._checkpointer() as checkpointer:
            graph = self._graph(checkpointer)
            config = self._config(thread_id)
            snapshot = graph.get_state(config)
            values = snapshot.values or {}
            if values.get("save_status") in {"saved", "unknown"}:
                raise OfferAgentStateError(
                    "This session is already finished (saved or unknown). "
                    "Start a new session."
                )
            if not snapshot.interrupts:
                raise StaleApprovalError(
                    "There is no pending draft approval for this session."
                )
            pending = snapshot.interrupts[0].value
            pending_version = (
                pending.get("draft_version") if isinstance(pending, dict) else None
            )
            if pending_version != draft_version:
                raise StaleApprovalError(
                    "Approval does not match the pending draft version. "
                    "Review the latest draft and approve it."
                )
            with request_auth_context(auth_headers):
                graph.invoke(
                    Command(
                        resume={
                            "action": "approve",
                            "draft_version": draft_version,
                        }
                    ),
                    config=config,
                )
            final = graph.get_state(config)
            return build_session_response(
                thread_id,
                final.values or {},
                tuple(final.interrupts or ()),
            )


__all__ = [
    "OfferAgentConfigError",
    "OfferAgentService",
    "OfferAgentStateError",
    "StaleApprovalError",
    "build_session_response",
    "libpq_connection_string",
    "postgres_checkpointer",
]

