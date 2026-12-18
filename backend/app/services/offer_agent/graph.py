r"""LangGraph workflow for the job-offer drafting agent.

Flow:
    START -> agent --(tool call)--> tools --> approval (interrupt) -> save_offer
                 \--(text)--> END              ^          |
                                                |--(revise)--> agent
                                                `--(approve)--> save_offer

No external side effect happens before the approval interrupt. The approval
node only reads state and calls ``interrupt``; it is safe to rerun on resume.
The model is never bound to ``create_offer`` and cannot approve a draft.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import ValidationError

from app.config import Settings
from app.schemas.offer import OfferFields
from app.services.offer_agent.drafting import (
    DraftOfferToolInput,
    FIELD_NAMES,
    apply_draft_tool,
    build_review,
    empty_draft,
)
from app.services.offer_agent.gateway import (
    OfferGateway,
    OfferSaveError,
    OfferSaveUnknownError,
    OfferSaveValidationError,
    current_auth_headers,
)
from app.services.offer_agent.llm import (
    OfferAgentLLM,
    OfferAgentLLMError,
    build_draft_offer_tool,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOOL_STEPS = 4


class OfferAgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    draft: dict[str, Any] | None
    draft_version: int
    field_sources: dict[str, str]
    generated_fields: list[str]
    offer_status: str
    phase: str
    save_status: str
    offer_id: str | None
    save_duplicate: bool
    last_error: str | None
    error_fields: list[str]
    missing_fields: list[str]
    tool_steps: int
    invalid_attempts: int
    last_decision: dict[str, Any] | None


SYSTEM_PROMPT = (
    "You are an HR job-offer drafting assistant. HR writes a short description "
    "or asks for a revision; you prepare structured offer fields for review.\n"
    "Rules:\n"
    "1. Call the draft_offer tool with endpoint-schema fields supported by the "
    "HR conversation. Factual fields (title, company, location, contract, "
    "remote, salary, seniority, experience, education, languages, skills, "
    "benefits) must come only from HR's input. Never invent salary, contract "
    "type, dates, company facts or placeholders.\n"
    "2. Only description and responsibilities are generated-text fields. If "
    "you generate or rewrite their text, list them in generated_fields. Every "
    "other field must be copied from HR's wording.\n"
    "3. Allowed fixed values: languages[].requirement is one of required, "
    "preferred, excluded, unspecified, \"\"; offer status is published. If HR "
    "asks for a value outside the backend-allowed values, ask HR instead.\n"
    "4. title is required. If it is missing, or a fact is ambiguous, ask HR a "
    "short question and wait; do not guess.\n"
    "5. For a revision, call draft_offer with only the fields that change. "
    "Any field edit creates a new draft version and needs fresh HR approval.\n"
    "6. You cannot approve an offer and cannot call create_offer. Never claim "
    "that an offer was saved. The application shows every field to HR and "
    "waits for explicit approval.\n"
    "Keep replies concise."
)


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


def _hr_text(messages: list[AnyMessage]) -> str:
    parts = [
        _content_text(message.content)
        for message in messages
        if isinstance(message, HumanMessage)
    ]
    return "\n".join(part for part in parts if part.strip())


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = str(error.get("msg") or "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "invalid model output"


def _system_prompt_for_state(state: OfferAgentState) -> str:
    draft = state.get("draft") or empty_draft()
    sources = state.get("field_sources") or {}
    generated = state.get("generated_fields") or []
    context = {
        "current_draft": {name: draft.get(name) for name in FIELD_NAMES},
        "generated_fields": generated,
        "field_sources": {name: sources.get(name, "empty") for name in FIELD_NAMES},
    }
    return (
        SYSTEM_PROMPT
        + "\nCurrent draft state (for revisions only): "
        + json.dumps(context, ensure_ascii=False)
    )


def _call_model_with_retry(
    llm: OfferAgentLLM,
    messages: list[BaseMessage],
    tools: list[BaseTool],
) -> AIMessage:
    last_error = "The drafting model returned an invalid response."
    for attempt in range(2):
        try:
            response = llm.invoke_with_tools(messages, tools)
        except OfferAgentLLMError as exc:
            last_error = exc.message
            if exc.retryable and attempt == 0:
                continue
            raise OfferAgentLLMError(exc.message, retryable=exc.retryable) from None
        if not isinstance(response, AIMessage):
            last_error = "The drafting model returned an invalid response."
            if attempt == 0:
                continue
            break
        if getattr(response, "invalid_tool_calls", None):
            last_error = "The model returned an invalid tool call."
            if attempt == 0:
                continue
            break
        tool_calls = list(response.tool_calls or [])
        if len(tool_calls) > 1:
            last_error = "The model returned more than one tool call at once."
            if attempt == 0:
                continue
            break
        if any(call.get("name") != "draft_offer" for call in tool_calls):
            last_error = "The model tried to use an unsupported tool."
            if attempt == 0:
                continue
            break
        if not tool_calls and not _content_text(response.content).strip():
            last_error = "The drafting model returned an empty response."
            if attempt == 0:
                continue
            break
        return response
    raise OfferAgentLLMError(last_error, retryable=False)


def build_offer_agent_graph(
    *,
    llm: OfferAgentLLM,
    gateway: OfferGateway,
    checkpointer: BaseCheckpointSaver,
    settings: Settings | None = None,
    max_tool_steps: int | None = None,
):
    tools = [build_draft_offer_tool()]
    step_limit = (
        max_tool_steps
        if max_tool_steps is not None
        else (settings.offer_agent_max_tool_steps if settings is not None else DEFAULT_MAX_TOOL_STEPS)
    )

    def agent_node(state: OfferAgentState) -> dict[str, Any]:
        used = int(state.get("tool_steps", 0))
        if used >= step_limit:
            error_text = (
                "I stopped because the tool-step limit for this message was "
                "reached. Please refine the request and try again."
            )
            return {
                "messages": [AIMessage(content=error_text)],
                "last_error": error_text,
                "error_fields": [],
                "phase": "error",
            }
        messages: list[AnyMessage] = list(state.get("messages") or [])
        call_messages: list[BaseMessage] = [
            SystemMessage(content=_system_prompt_for_state(state)),
            *messages,
        ]
        try:
            response = _call_model_with_retry(llm, call_messages, tools)
        except OfferAgentLLMError as exc:
            return {
                "messages": [AIMessage(content=exc.message)],
                "last_error": exc.message,
                "error_fields": [],
                "phase": "error",
            }

        tool_calls = list(response.tool_calls or [])
        if tool_calls:
            if used + len(tool_calls) > step_limit:
                error_text = (
                    "I stopped because the tool-step limit for this message was "
                    "reached. Please refine the request and try again."
                )
                return {
                    "messages": [AIMessage(content=error_text)],
                    "last_error": error_text,
                    "error_fields": [],
                    "phase": "error",
                }
            return {
                "messages": [response],
                "tool_steps": used + len(tool_calls),
                "last_error": None,
                "error_fields": [],
                "phase": "collecting",
            }
        return {
            "messages": [response],
            "last_error": None,
            "error_fields": [],
            "phase": "collecting",
        }

    def _invalid_tool_output(
        state: OfferAgentState, tool_call_id: str, error_text: str
    ) -> dict[str, Any]:
        attempts = int(state.get("invalid_attempts", 0)) + 1
        tool_message = ToolMessage(
            content=json.dumps({"ok": False, "error": error_text}, ensure_ascii=False),
            tool_call_id=tool_call_id,
            name="draft_offer",
        )
        if attempts >= 2:
            user_message = (
                "I could not validate the drafted offer fields after a retry: "
                f"{error_text}. Please check the details and try again."
            )
            return {
                "messages": [tool_message, AIMessage(content=user_message)],
                "invalid_attempts": attempts,
                "last_error": user_message,
                "error_fields": [],
                "phase": "error",
            }
        return {
            "messages": [tool_message],
            "invalid_attempts": attempts,
            "last_error": None,
            "error_fields": [],
            "phase": "collecting",
        }

    def tools_node(state: OfferAgentState) -> dict[str, Any]:
        messages: list[AnyMessage] = list(state.get("messages") or [])
        last_ai = next(
            (message for message in reversed(messages) if isinstance(message, AIMessage)),
            None,
        )
        if last_ai is None or not last_ai.tool_calls:
            error_text = "The model did not provide a draft offer."
            return {
                "messages": [AIMessage(content=error_text)],
                "last_error": error_text,
                "phase": "error",
            }
        call = last_ai.tool_calls[0]
        tool_call_id = str(call.get("id") or f"call_{state.get('tool_steps', 0)}")
        args = call.get("args")
        try:
            tool_input = DraftOfferToolInput.model_validate(args or {})
        except ValidationError as exc:
            return _invalid_tool_output(
                state, tool_call_id, _format_validation_error(exc)
            )

        result = apply_draft_tool(
            state.get("draft"),
            state.get("field_sources"),
            state.get("generated_fields"),
            tool_input,
            _hr_text(messages),
        )
        if result.errors:
            return _invalid_tool_output(
                state, tool_call_id, "; ".join(result.errors)
            )

        draft_version = int(state.get("draft_version", 0)) + 1
        if result.missing_fields:
            missing = list(result.missing_fields)
            payload = {
                "ok": True,
                "draft_version": draft_version,
                "fields": result.draft,
                "missing_fields": missing,
                "message": (
                    "Draft updated, but required fields are missing: "
                    + ", ".join(missing)
                    + ". Ask HR for them; do not invent values."
                ),
            }
            tool_message = ToolMessage(
                content=json.dumps(payload, ensure_ascii=False),
                tool_call_id=tool_call_id,
                name="draft_offer",
            )
            return {
                "messages": [tool_message],
                "draft": result.draft,
                "draft_version": draft_version,
                "field_sources": result.field_sources,
                "generated_fields": result.generated_fields,
                "missing_fields": missing,
                "invalid_attempts": 0,
                "last_error": None,
                "error_fields": [],
                "phase": "collecting",
            }

        strict_fields = result.strict_fields or result.draft
        payload = {
            "ok": True,
            "draft_version": draft_version,
            "fields": strict_fields,
            "missing_fields": [],
            "message": "Draft validated against OfferFields and ready for HR review.",
        }
        tool_message = ToolMessage(
            content=json.dumps(payload, ensure_ascii=False),
            tool_call_id=tool_call_id,
            name="draft_offer",
        )
        review_message = AIMessage(
            content=(
                "I have prepared the offer draft. Please review every field, "
                "approve to save it, or send the changes you want."
            )
        )
        return {
            "messages": [tool_message, review_message],
            "draft": strict_fields,
            "draft_version": draft_version,
            "field_sources": result.field_sources,
            "generated_fields": result.generated_fields,
            "missing_fields": [],
            "invalid_attempts": 0,
            "last_error": None,
            "error_fields": [],
            "phase": "awaiting_approval",
        }

    def approval_node(state: OfferAgentState) -> dict[str, Any]:
        review = build_review(
            state.get("draft"),
            state.get("field_sources"),
            state.get("generated_fields"),
            state.get("draft_version", 0),
            state.get("offer_status") or "published",
        )
        decision = interrupt(review)
        if not isinstance(decision, dict):
            return {
                "last_decision": None,
                "last_error": "Invalid approval decision.",
                "phase": "error",
            }
        action = decision.get("action")
        if action == "revise":
            message = str(decision.get("message") or "").strip()
            if not message:
                return {
                    "last_decision": decision,
                    "last_error": "Revision message cannot be empty.",
                    "phase": "error",
                }
            return {
                "last_decision": decision,
                "messages": [HumanMessage(content=message)],
                "tool_steps": 0,
                "invalid_attempts": 0,
                "missing_fields": [],
                "last_error": None,
                "error_fields": [],
                "phase": "collecting",
            }
        if action == "approve":
            if decision.get("draft_version") != state.get("draft_version", 0):
                return {
                    "last_decision": decision,
                    "last_error": (
                        "The approval does not match the latest draft version. "
                        "Review and approve the latest draft."
                    ),
                    "phase": "error",
                }
            return {
                "last_decision": decision,
                "last_error": None,
                "error_fields": [],
                "phase": "collecting",
            }
        return {
            "last_decision": decision,
            "last_error": "Unsupported approval decision.",
            "phase": "error",
        }

    def save_node(state: OfferAgentState) -> dict[str, Any]:
        decision = state.get("last_decision") or {}
        if (
            decision.get("action") != "approve"
            or decision.get("draft_version") != state.get("draft_version", 0)
        ):
            user_message = "The offer was not saved because approval is missing or stale."
            return {
                "save_status": "not_saved",
                "phase": "error",
                "last_error": user_message,
                "error_fields": [],
                "offer_id": None,
                "messages": [AIMessage(content=user_message)],
            }
        try:
            strict = OfferFields.model_validate(state.get("draft") or {})
        except ValidationError as exc:
            error_text = _format_validation_error(exc)
            user_message = f"The offer was not saved because the draft is invalid: {error_text}"
            return {
                "save_status": "not_saved",
                "phase": "error",
                "last_error": user_message,
                "error_fields": [],
                "offer_id": None,
                "messages": [AIMessage(content=user_message)],
            }

        fields = strict.model_dump()
        status = state.get("offer_status") or "published"
        try:
            outcome = gateway.create_offer(
                fields, status, current_auth_headers()
            )
        except OfferSaveValidationError as exc:
            error_fields = list(exc.fields)
            field_text = (
                f" Failing fields: {', '.join(error_fields)}." if error_fields else ""
            )
            user_message = (
                f"The offer endpoint rejected the draft: {exc.message}.{field_text} "
                "Please revise the fields and approve again."
            )
            return {
                "save_status": "not_saved",
                "phase": "error",
                "last_error": user_message,
                "error_fields": error_fields,
                "offer_id": None,
                "messages": [AIMessage(content=user_message)],
            }
        except OfferSaveUnknownError as exc:
            return {
                "save_status": "unknown",
                "phase": "unknown",
                "last_error": exc.message,
                "error_fields": [],
                "offer_id": None,
                "messages": [AIMessage(content=exc.message)],
            }
        except OfferSaveError as exc:
            return {
                "save_status": "not_saved",
                "phase": "error",
                "last_error": exc.message,
                "error_fields": list(exc.fields),
                "offer_id": None,
                "messages": [AIMessage(content=exc.message)],
            }
        except Exception:  # noqa: BLE001 - never expose headers or stack to HR
            logger.exception("offer_agent_save_unexpected")
            user_message = (
                "The offer was not saved and its status is unknown after an "
                "unexpected error. Check the offers list before trying again."
            )
            return {
                "save_status": "unknown",
                "phase": "unknown",
                "last_error": user_message,
                "error_fields": [],
                "offer_id": None,
                "messages": [AIMessage(content=user_message)],
            }

        duplicate_note = (
            " (an identical offer already existed and was reused)"
            if outcome.duplicate
            else ""
        )
        user_message = (
            f"Offer saved successfully. Offer id: {outcome.offer_id}{duplicate_note}."
        )
        return {
            "save_status": "saved",
            "phase": "saved",
            "offer_id": outcome.offer_id,
            "save_duplicate": outcome.duplicate,
            "last_error": None,
            "error_fields": [],
            "messages": [AIMessage(content=user_message)],
        }

    def route_after_agent(state: OfferAgentState) -> str:
        if state.get("phase") == "error":
            return END
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    def route_after_tools(state: OfferAgentState) -> str:
        if state.get("phase") == "error":
            return END
        if state.get("phase") == "awaiting_approval":
            return "approval"
        return "agent"

    def route_after_approval(state: OfferAgentState) -> str:
        if state.get("phase") == "error":
            return END
        decision = state.get("last_decision") or {}
        if decision.get("action") == "revise":
            return "agent"
        if decision.get("action") == "approve":
            return "save_offer"
        return END

    builder = StateGraph(OfferAgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("approval", approval_node)
    builder.add_node("save_offer", save_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent)
    builder.add_conditional_edges("tools", route_after_tools)
    builder.add_conditional_edges("approval", route_after_approval)
    builder.add_edge("save_offer", END)
    return builder.compile(checkpointer=checkpointer)
