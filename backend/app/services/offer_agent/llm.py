"""ChatOpenAI adapter for the offer agent.

Only the model-facing drafting tool is bound here. ``create_offer`` is not
exposed to the model: it runs only after the authenticated HR approval
interrupt.
"""

from __future__ import annotations

from typing import Any, Protocol
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.services.offer_agent.drafting import DraftOfferToolInput


class OfferAgentConfigError(RuntimeError):
    """The offer-agent model is missing or configured unsafely."""


class OfferAgentLLMError(RuntimeError):
    """Safe, user-facing model failure; never includes credentials."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class OfferAgentLLM(Protocol):
    def invoke_with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool]
    ) -> AIMessage: ...


def _draft_offer_stub(**_kwargs: Any) -> str:
    """Placeholder: the graph executes draft_offer from the tool call args."""
    return ""


DRAFT_OFFER_DESCRIPTION = (
    "Draft or revise the structured job-offer fields from the HR description or "
    "revision request. Pass only fields supported by the HR input (factual "
    "fields must be copied from HR; never invent salary, contract type, dates "
    "or company facts). Missing required fields stay empty so the agent can ask "
    "HR. Allowed language requirement values are required|preferred|excluded|"
    "unspecified|\"\". Only description and responsibilities may be listed in "
    "generated_fields; mark them there when you write generated text. Returns "
    "the endpoint OfferFields schema fields for review."
)


def build_draft_offer_tool() -> BaseTool:
    return StructuredTool.from_function(
        func=_draft_offer_stub,
        name="draft_offer",
        description=DRAFT_OFFER_DESCRIPTION,
        args_schema=DraftOfferToolInput,
    )


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status in (408, 429) or status >= 500):
        return True
    name = type(exc).__name__.lower()
    return any(
        token in name
        for token in (
            "timeout",
            "ratelimit",
            "connection",
            "internalserver",
            "serviceunavailable",
        )
    )


def _llm_error_for(exc: Exception) -> OfferAgentLLMError:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    if status in (401, 403):
        return OfferAgentLLMError(
            "The drafting model endpoint rejected the credentials. "
            "Check FREELM_API_KEY and FREELM_MODEL.",
            retryable=False,
        )
    if status in (400, 404):
        return OfferAgentLLMError(
            "The drafting model endpoint rejected the request. "
            "Check FREELM_MODEL and FREELM_API_BASE.",
            retryable=False,
        )
    if "connection" in name or isinstance(exc, ConnectionError):
        return OfferAgentLLMError(
            "Could not reach the drafting model endpoint. "
            "Check FREELM_API_BASE and network access, then try again.",
            retryable=True,
        )
    if _is_retryable(exc):
        return OfferAgentLLMError(
            "The drafting model is temporarily unavailable "
            "(timeout or rate limit). Please try again.",
            retryable=True,
        )
    return OfferAgentLLMError(
        "The drafting model could not complete the request. "
        "Check the FREELM configuration and try again.",
        retryable=False,
    )


class LangChainOfferLLM:
    """Thin sync wrapper around a fixed ``ChatOpenAI`` model."""

    def __init__(self, chat: ChatOpenAI) -> None:
        self._chat = chat

    def invoke_with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool]
    ) -> AIMessage:
        try:
            response = self._chat.bind_tools(tools).invoke(messages)
        except Exception as exc:  # noqa: BLE001 - converted to a safe error
            raise _llm_error_for(exc) from None
        if not isinstance(response, AIMessage):
            raise OfferAgentLLMError(
                "The drafting model returned an invalid response.",
                retryable=False,
            )
        return response


def build_offer_agent_llm(settings: Settings) -> LangChainOfferLLM:
    """Build the fixed tool-calling model from the FREELM_* environment."""
    model = (settings.freelm_model or "").strip()
    if not model:
        raise OfferAgentConfigError("FREELM_MODEL is not configured.")
    if model.lower() == "auto":
        raise OfferAgentConfigError(
            'FREELM_MODEL must be a fixed tool-calling model; "auto" is not allowed.'
        )
    base_url = (settings.freelm_api_base or "").strip().rstrip("/")
    if not base_url:
        raise OfferAgentConfigError("FREELM_API_BASE is not configured.")
    parsed_base = urlparse(base_url)
    if parsed_base.scheme not in {"http", "https"} or not parsed_base.hostname:
        raise OfferAgentConfigError(
            "FREELM_API_BASE must be an http(s) URL, e.g. http://host/v1."
        )
    if parsed_base.hostname.lower().endswith(".invalid"):
        raise OfferAgentConfigError(
            "FREELM_API_BASE is still the example placeholder; set your real "
            "OpenAI-compatible freellmapi base URL."
        )
    api_key = settings.freelm_api_key.get_secret_value().strip()
    if not api_key:
        raise OfferAgentConfigError("FREELM_API_KEY is not configured.")
    chat = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=settings.offer_agent_llm_timeout_seconds,
        max_retries=0,
    )
    return LangChainOfferLLM(chat)
