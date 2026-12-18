"""Offer drafting agent tests: graph, idempotent save gateway, API routes."""

from __future__ import annotations

import json
import unittest
from contextlib import contextmanager
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from app.api.main import create_app
from app.config import Settings
from app.services.offer_agent.drafting import (
    FIELD_NAMES,
    DraftOfferToolInput,
    apply_draft_tool,
)
from app.services.offer_agent.gateway import (
    OfferCreationGateway,
    OfferEndpointAmbiguous,
    OfferEndpointRateLimit,
    OfferEndpointValidationError,
    OfferGateway,
    OfferSaveError,
    OfferSaveOutcome,
    OfferSaveUnknownError,
    OfferSaveValidationError,
    parse_validation_detail,
)
from app.services.offer_agent.llm import (
    OfferAgentConfigError,
    build_offer_agent_llm,
)
from app.services.offer_agent.service import OfferAgentService
from tests.base import DatabaseTestCase, test_session_factory

AUTH = {"X-API-Key": "test-api-key"}

HR_TEXT = (
    "We are hiring a Backend Python Developer at Acme in Casablanca. "
    "Contract: CDI. 3 years of experience. Required skill: Python. "
    "Description: build APIs."
)


def tool_call(name: str, args: dict[str, Any], call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def valid_draft_args() -> dict[str, Any]:
    return {
        "fields": {
            "title": "Backend Python Developer",
            "company": "Acme",
            "location": "Casablanca",
            "contract": "CDI",
            "experience": {"min_years": 3},
            "required_skills": ["Python"],
            "description": "Build APIs for our clients and maintain services.",
        },
        "generated_fields": ["description"],
    }


class ScriptedLLM:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[BaseMessage], list[str]]] = []

    def invoke_with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool]
    ) -> AIMessage:
        self.calls.append((list(messages), [tool.name for tool in tools]))
        if not self.responses:
            return AIMessage(content="No more scripted responses.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(messages)
        return response


class RecordingGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], str, dict[str, str]]] = []
        self.error: Exception | None = None
        self.outcome = OfferSaveOutcome(offer_id="offer-123", duplicate=False)

    def create_offer(self, fields, status, auth_headers) -> OfferSaveOutcome:
        self.calls.append((dict(fields), status, dict(auth_headers)))
        if self.error is not None:
            raise self.error
        return self.outcome


class FakeEndpointClient:
    def __init__(self, actions: list[Any]) -> None:
        self.actions = list(actions)
        self.calls: list[tuple[dict[str, Any], str, dict[str, str]]] = []

    def post_offer(self, fields, status, auth_headers):
        self.calls.append((dict(fields), status, dict(auth_headers)))
        action = self.actions.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


@contextmanager
def memory_checkpointer(saver: InMemorySaver):
    yield saver


class GatewayTests(unittest.TestCase):
    def test_validation_detail_parses_service_message(self) -> None:
        message, fields = parse_validation_detail(
            {
                "detail": {
                    "error": "invalid_offer",
                    "message": "title: Field required; experience.min_years: bad",
                }
            },
            "",
        )
        self.assertIn("Field required", message)
        self.assertEqual(fields, ["title", "experience.min_years"])

    def test_validation_detail_parses_fastapi_422_list(self) -> None:
        message, fields = parse_validation_detail(
            {
                "detail": [
                    {
                        "loc": ["body", "fields", "languages", 0, "requirement"],
                        "msg": "Input should be 'required'",
                    }
                ]
            },
            "",
        )
        self.assertIn("languages.0.requirement", message)
        self.assertEqual(fields, ["languages.0.requirement"])

    def test_ambiguous_save_found_by_lookup_is_not_retried(self) -> None:
        client = FakeEndpointClient([OfferEndpointAmbiguous("timeout")])
        gateway = OfferCreationGateway(
            client,
            lookup_existing=lambda fields: "existing-id",
        )
        outcome = gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(outcome.offer_id, "existing-id")
        self.assertTrue(outcome.duplicate)
        self.assertEqual(len(client.calls), 1)

    def test_ambiguous_save_checks_then_retries_once(self) -> None:
        client = FakeEndpointClient(
            [OfferEndpointAmbiguous("timeout"), {"id": "new-id", "duplicate": False}]
        )
        lookups: list[int] = []

        def lookup(fields):
            lookups.append(1)
            return None

        gateway = OfferCreationGateway(client, lookup_existing=lookup)
        outcome = gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(outcome.offer_id, "new-id")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(lookups), 1)

    def test_unverifiable_timeout_is_unknown_and_not_retried(self) -> None:
        client = FakeEndpointClient([OfferEndpointAmbiguous("timeout")])

        def failing_lookup(fields):
            raise RuntimeError("db down")

        gateway = OfferCreationGateway(client, lookup_existing=failing_lookup)
        with self.assertRaises(OfferSaveUnknownError):
            gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(len(client.calls), 1)

    def test_two_ambiguous_attempts_without_offer_is_unknown(self) -> None:
        client = FakeEndpointClient(
            [OfferEndpointAmbiguous("timeout"), OfferEndpointAmbiguous("timeout")]
        )
        gateway = OfferCreationGateway(
            client, lookup_existing=lambda fields: None
        )
        with self.assertRaises(OfferSaveUnknownError):
            gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(len(client.calls), 2)

    def test_validation_error_surfaces_fields(self) -> None:
        client = FakeEndpointClient(
            [OfferEndpointValidationError("title: bad", ["title"])]
        )
        gateway = OfferCreationGateway(client)
        with self.assertRaises(OfferSaveValidationError) as ctx:
            gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(ctx.exception.fields, ["title"])

    def test_rate_limit_retries_once_then_reports_not_saved(self) -> None:
        client = FakeEndpointClient(
            [OfferEndpointRateLimit("429"), OfferEndpointRateLimit("429")]
        )
        gateway = OfferCreationGateway(client)
        with self.assertRaises(OfferSaveError):
            gateway.create_offer({"title": "Dev"}, "published", AUTH)
        self.assertEqual(len(client.calls), 2)


class DraftingTests(unittest.TestCase):
    def test_invented_factual_field_is_rejected(self) -> None:
        tool_input = DraftOfferToolInput.model_validate(
            {
                "fields": {
                    "title": "Backend Python Developer",
                    "company": "Acme",
                    "salary": "99999 MAD",
                }
            }
        )
        result = apply_draft_tool(
            None,
            None,
            None,
            tool_input,
            HR_TEXT,
        )
        self.assertTrue(result.errors)
        self.assertIn("salary", result.errors[0])
        self.assertFalse(result.valid)

    def test_generated_description_skips_grounding(self) -> None:
        tool_input = DraftOfferToolInput.model_validate(valid_draft_args())
        result = apply_draft_tool(None, None, None, tool_input, HR_TEXT)
        self.assertEqual(result.errors, [])
        self.assertTrue(result.valid)
        self.assertIn("description", result.generated_fields)
        self.assertEqual(result.field_sources["description"], "generated")
        self.assertIsNotNone(result.strict_fields)

    def test_llm_config_rejects_auto_model(self) -> None:
        settings = Settings(
            freelm_model="auto",
            freelm_api_base="http://localhost:4000/v1",
            freelm_api_key="secret",
        )
        with self.assertRaises(OfferAgentConfigError):
            build_offer_agent_llm(settings)

    def test_llm_config_requires_base_and_model(self) -> None:
        with self.assertRaises(OfferAgentConfigError):
            build_offer_agent_llm(
                Settings(freelm_model="gpt-4o-mini", freelm_api_base="", freelm_api_key="x")
            )


class OfferAgentApiTests(DatabaseTestCase):
    def make_service(
        self,
        llm: ScriptedLLM,
        gateway: RecordingGateway | None = None,
        *,
        max_tool_steps: int | None = None,
        use_postgres: bool = False,
    ) -> tuple[OfferAgentService, RecordingGateway, InMemorySaver]:
        saver = InMemorySaver()
        gateway = gateway or RecordingGateway()
        service = OfferAgentService(
            settings=self.settings,
            session_factory=test_session_factory,
            llm=llm,
            gateway=gateway,
            checkpointer_factory=None
            if use_postgres
            else (lambda: memory_checkpointer(saver)),
            max_tool_steps=max_tool_steps,
        )
        return service, gateway, saver

    def make_client(self, service: OfferAgentService) -> TestClient:
        app = create_app(self.settings, test_session_factory)
        app.state.offer_agent_service = service
        return TestClient(app)

    def test_draft_review_and_approve_saves_once(self) -> None:
        llm = ScriptedLLM([tool_call("draft_offer", valid_draft_args())])
        service, gateway, saver = self.make_service(llm)
        client = self.make_client(service)

        created = client.post("/offers/agent/sessions", headers=AUTH)
        self.assertEqual(created.status_code, 201)
        thread_id = created.json()["thread_id"]

        response = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": HR_TEXT},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["phase"], "awaiting_approval")
        self.assertEqual(body["draft_version"], 1)
        self.assertEqual(body["status"], "not_saved")
        self.assertEqual(set(body["review"]["fields"].keys()), set(FIELD_NAMES))
        self.assertEqual(body["generated_fields"], ["description"])
        self.assertEqual(body["review"]["field_sources"]["description"], "generated")
        self.assertEqual(body["review"]["field_sources"]["salary"], "empty")
        # The model is never given create_offer or an approval tool.
        self.assertEqual(llm.calls[0][1], ["draft_offer"])
        self.assertEqual(gateway.calls, [])

        stale = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 99},
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.json()["detail"]["error"], "stale_approval")
        self.assertEqual(gateway.calls, [])

        approved = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        self.assertEqual(approved.status_code, 200)
        saved = approved.json()
        self.assertEqual(saved["status"], "saved")
        self.assertEqual(saved["phase"], "saved")
        self.assertEqual(saved["offer_id"], "offer-123")
        self.assertEqual(len(gateway.calls), 1)
        fields, status, headers = gateway.calls[0]
        self.assertEqual(fields["title"], "Backend Python Developer")
        self.assertEqual(fields["responsibilities"], [])
        self.assertEqual(status, "published")
        self.assertEqual(headers.get("X-API-Key"), "test-api-key")
        # Caller credentials never appear in the API payload or checkpoint state.
        self.assertNotIn("test-api-key", json.dumps(saved))
        self.assertNotIn("test-api-key", repr(saver.storage))

        again = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        self.assertEqual(again.status_code, 409)
        self.assertEqual(len(gateway.calls), 1)

    def test_missing_title_asks_hr_without_interrupt_or_save(self) -> None:
        llm = ScriptedLLM(
            [
                tool_call(
                    "draft_offer",
                    {"fields": {"company": "Acme"}},
                ),
                AIMessage(content="What is the job title?"),
            ]
        )
        service, gateway, _ = self.make_service(llm)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": "We need someone at Acme."},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["review"])
        self.assertEqual(body["phase"], "collecting")
        self.assertEqual(body["missing_fields"], ["title"])
        self.assertEqual(body["fields"]["company"], "Acme")
        self.assertEqual(gateway.calls, [])
        self.assertTrue(
            any("job title" in message["content"] for message in body["messages"])
        )

    def test_grounding_error_is_retried_once_then_succeeds(self) -> None:
        bad = {
            "fields": {
                "title": "Developer",
                "company": "Acme",
                "salary": "50000 MAD",
            }
        }
        good = {"fields": {"title": "Developer", "company": "Acme"}}
        llm = ScriptedLLM(
            [
                tool_call("draft_offer", bad, "call-1"),
                tool_call("draft_offer", good, "call-2"),
            ]
        )
        service, _, _ = self.make_service(llm)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": "We hire a Developer at Acme."},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["phase"], "awaiting_approval")
        self.assertEqual(body["fields"]["salary"], "")
        self.assertEqual(len(llm.calls), 2)

    def test_invalid_model_output_twice_surfaces_clear_error(self) -> None:
        bad = {
            "fields": {
                "title": "Developer",
                "company": "Acme",
                "salary": "50000 MAD",
            }
        }
        llm = ScriptedLLM(
            [
                tool_call("draft_offer", bad, "call-1"),
                tool_call("draft_offer", bad, "call-2"),
            ]
        )
        service, gateway, _ = self.make_service(llm)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": "We hire a Developer at Acme."},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["phase"], "error")
        self.assertIsNone(body["review"])
        self.assertIn("could not validate", body["error"])
        self.assertEqual(gateway.calls, [])
        self.assertEqual(len(llm.calls), 2)

    def test_tool_step_limit_per_hr_message(self) -> None:
        llm = ScriptedLLM(
            [
                tool_call("draft_offer", valid_draft_args(), "call-1"),
                tool_call("draft_offer", valid_draft_args(), "call-2"),
            ]
        )
        service, _, _ = self.make_service(llm, max_tool_steps=1)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": "We need a title and company."},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["phase"], "error")
        self.assertIn("tool-step limit", body["error"])
        self.assertEqual(len(llm.calls), 1)

    def test_revision_creates_new_version_and_requires_fresh_approval(self) -> None:
        revised = valid_draft_args()
        revised["fields"] = {"salary": "10000 MAD"}
        llm = ScriptedLLM(
            [
                tool_call("draft_offer", valid_draft_args(), "call-1"),
                tool_call("draft_offer", revised, "call-2"),
            ]
        )
        service, gateway, _ = self.make_service(llm)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        first = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": HR_TEXT},
        )
        self.assertEqual(first.json()["draft_version"], 1)
        revision = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={
                "message": "Please set the salary to 10000 MAD.",
            },
        )
        self.assertEqual(revision.status_code, 200)
        body = revision.json()
        self.assertEqual(body["draft_version"], 2)
        self.assertEqual(body["phase"], "awaiting_approval")
        self.assertEqual(body["fields"]["salary"], "10000 MAD")
        self.assertEqual(gateway.calls, [])

        stale = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(gateway.calls, [])
        ok = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 2},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["status"], "saved")
        self.assertEqual(len(gateway.calls), 1)

    def test_endpoint_validation_error_surfaces_failing_fields(self) -> None:
        llm = ScriptedLLM([tool_call("draft_offer", valid_draft_args())])
        gateway = RecordingGateway()
        gateway.error = OfferSaveValidationError(
            "title: bad", ["title", "languages.0.requirement"]
        )
        service, _, _ = self.make_service(llm, gateway)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": HR_TEXT},
        )
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "not_saved")
        self.assertEqual(
            body["error_fields"], ["title", "languages.0.requirement"]
        )
        self.assertIn("Failing fields", body["error"])

    def test_unknown_save_status_blocks_further_messages(self) -> None:
        llm = ScriptedLLM([tool_call("draft_offer", valid_draft_args())])
        gateway = RecordingGateway()
        gateway.error = OfferSaveUnknownError(
            "The save request timed out; status is unknown."
        )
        service, _, _ = self.make_service(llm, gateway)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": HR_TEXT},
        )
        response = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        body = response.json()
        self.assertEqual(body["status"], "unknown")
        self.assertIsNone(body["offer_id"])
        follow_up = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": "try again"},
        )
        self.assertEqual(follow_up.status_code, 409)

    def test_postgres_saver_persists_session_state(self) -> None:
        llm = ScriptedLLM([tool_call("draft_offer", valid_draft_args())])
        service, gateway, _ = self.make_service(llm, use_postgres=True)
        client = self.make_client(service)
        thread_id = client.post("/offers/agent/sessions", headers=AUTH).json()[
            "thread_id"
        ]
        sent = client.post(
            f"/offers/agent/sessions/{thread_id}/messages",
            headers=AUTH,
            json={"message": HR_TEXT},
        )
        self.assertEqual(sent.status_code, 200)
        fetched = client.get(
            f"/offers/agent/sessions/{thread_id}",
            headers=AUTH,
        )
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["phase"], "awaiting_approval")
        self.assertEqual(fetched.json()["draft_version"], 1)
        approved = client.post(
            f"/offers/agent/sessions/{thread_id}/approve",
            headers=AUTH,
            json={"draft_version": 1},
        )
        self.assertEqual(approved.status_code, 200)
        self.assertEqual(approved.json()["status"], "saved")
        self.assertEqual(len(gateway.calls), 1)


if __name__ == "__main__":
    unittest.main()
