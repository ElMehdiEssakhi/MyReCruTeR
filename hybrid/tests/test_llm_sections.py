"""NuExtract prompt, output parsing, Pydantic validation and retry tests."""
from __future__ import annotations

import json
import unittest

from hybrid.llm_sections import (
    GenerateResponse,
    SectionLLM,
    build_messages,
    build_prompt,
    load_template,
    output_body,
    validate_payload,
)


class FakeClient:
    model = "fake:latest"
    base_url = "http://localhost:11434"
    timeout = 1.0

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def generate(self, prompt, *, model=None):
        self.prompts.append(prompt)
        content = self.answers.pop(0)
        return GenerateResponse(content=content, model=self.model, latency_ms=1.0)


class FakeChatClient:
    model = "gemma3:1b"
    base_url = "http://localhost:11434"
    timeout = 1.0

    def __init__(self, answers):
        self.answers = list(answers)
        self.messages_history = []

    def chat(self, messages, model=None, format_json=None, **kwargs):
        self.messages_history.append(messages)
        content = self.answers.pop(0)
        return GenerateResponse(content=content, model=self.model, latency_ms=1.0)


class PromptTests(unittest.TestCase):
    def test_templates_exist(self):
        for name in ("experience", "education", "certifications", "summary"):
            template = load_template(name)
            self.assertIsInstance(template, dict)

    def test_prompt_shape(self):
        template = {"title": "verbatim-string"}
        prompt = build_prompt(template, "  Dev chez OCP  ")
        expected = (
            "<|input|>\n### Template:\n"
            + json.dumps(template, ensure_ascii=False, indent=2)
            + "\n### Text:\nDev chez OCP\n<|output|>"
        )
        self.assertEqual(prompt, expected)

    def test_output_body_between_markers(self):
        raw = "noise<|output|>  {\"a\": 1}  <|end-output|>trailing"
        self.assertEqual(output_body(raw), '{"a": 1}')

    def test_output_body_without_close_marker(self):
        self.assertEqual(output_body("<|output|>{\"a\": 1}"), '{"a": 1}')


class ValidationTests(unittest.TestCase):
    def test_experience_coercion(self):
        payload = validate_payload("experience", {
            "title": "Dev",
            "company": None,
            "start": 2025,
            "end": "",
            "bullets": "Documentation",
        })
        self.assertEqual(payload["company"], "")
        self.assertEqual(payload["start"], "2025")
        self.assertEqual(payload["bullets"], ["Documentation"])

    def test_education_list(self):
        payload = validate_payload("education", [
            {"degree": "Master", "institution": "ENSA",
             "start_year": 2018, "end_year": 2020},
        ])
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0]["start_year"], "2018")

    def test_certifications(self):
        self.assertEqual(
            validate_payload("certifications", {"certifications": ["MOS"]}),
            ["MOS"],
        )

    def test_summary(self):
        self.assertEqual(
            validate_payload("summary", {"summary": "Profil"}),
            {"summary": "Profil"},
        )


class RetryTests(unittest.TestCase):
    def test_retry_once_then_success(self):
        client = FakeClient([
            "not json",
            '{"title": "Dev", "company": "OCP", "start": "2025", '
            '"end": "", "bullets": ["x"]}',
        ])
        llm = SectionLLM(client=client)
        outcome = llm.extract("experience", "Dev chez OCP 2025")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertEqual(outcome.payload["company"], "OCP")
        self.assertEqual(len(client.prompts), 2)

    def test_two_failures_are_reported(self):
        client = FakeClient(["not json", "still not json"])
        llm = SectionLLM(client=client)
        outcome = llm.extract("experience", "Dev chez OCP")
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertIn("invalid JSON", outcome.error)
        self.assertEqual(outcome.raw, "still not json")

    def test_valid_first_answer_is_one_call(self):
        client = FakeClient([
            '{"title": "Dev", "company": "", "start": "", "end": "", '
            '"bullets": []}',
        ])
        outcome = SectionLLM(client=client).extract("experience", "Dev")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 1)

    def test_schema_failure_is_retried(self):
        client = FakeClient([
            "[1, 2]",
            '{"title": "Dev", "bullets": ["ok"]}',
        ])
        outcome = SectionLLM(client=client).extract("experience", "Dev\n- ok")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertEqual(outcome.payload["bullets"], ["ok"])


EXPERIENCE_BLOCK = (
    "Développeur Backend, OCP Group\n"
    "05/2025 - Présent\n"
    "- Rédaction de la documentation technique complète\n"
    "- Mise en place de Docker et Kubernetes"
)


class ChatPromptTests(unittest.TestCase):
    def test_build_messages_roles_and_content(self):
        template = load_template("experience")
        messages = build_messages("experience", template, "  Dev chez OCP  ")
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("ONLY the JSON object", messages[0]["content"])
        self.assertIn('"title"', messages[1]["content"])
        self.assertIn("Dev chez OCP", messages[1]["content"])
        self.assertNotIn("<|input|>", messages[1]["content"])

    def test_style_selected_by_model_tag(self):
        chat_llm = SectionLLM(model="gemma3:1b")
        self.assertEqual(chat_llm.style, "default")
        self.assertTrue(hasattr(chat_llm.client, "chat"))
        raw_llm = SectionLLM(model="nuextract:latest")
        self.assertEqual(raw_llm.style, "nuextract")
        self.assertTrue(hasattr(raw_llm.client, "generate"))

    def test_chat_education_wrapped_shape(self):
        client = FakeChatClient([
            '{"education": [{"degree": "Master", "institution": "ENSA", '
            '"start_year": "2018", "end_year": "2020"}]}',
        ])
        outcome = SectionLLM(client=client).extract(
            "education", "2018 - 2020 Master ENSA"
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(len(outcome.payload), 1)
        self.assertEqual(outcome.payload[0]["institution"], "ENSA")


class ExperienceGuardTests(unittest.TestCase):
    def test_truncated_bullet_overwritten_from_block(self):
        client = FakeChatClient([
            '{"title": "Développeur Backend", "company": "OCP Group", '
            '"start": "05/2025", "end": "Présent", '
            '"bullets": ["Rédaction"]}',
        ])
        outcome = SectionLLM(client=client).extract(
            "experience", EXPERIENCE_BLOCK
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 1)
        self.assertEqual(
            outcome.payload["bullets"],
            [
                "Rédaction de la documentation technique complète",
                "Mise en place de Docker et Kubernetes",
            ],
        )

    def test_recased_company_retried_then_ok(self):
        client = FakeChatClient([
            '{"title": "Développeur Backend", "company": "ocp group", '
            '"start": "05/2025", "end": "Présent", "bullets": []}',
            '{"title": "Développeur Backend", "company": "OCP Group", '
            '"start": "05/2025", "end": "Présent", "bullets": []}',
        ])
        outcome = SectionLLM(client=client).extract(
            "experience", EXPERIENCE_BLOCK
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertEqual(outcome.payload["company"], "OCP Group")
        self.assertIn(
            "verbatim",
            client.messages_history[1][1]["content"],
        )

    def test_recased_company_twice_fails_verbatim(self):
        bad = (
            '{"title": "Développeur Backend", "company": "ocp group", '
            '"start": "05/2025", "end": "Présent", "bullets": []}'
        )
        client = FakeChatClient([bad, bad])
        outcome = SectionLLM(client=client).extract(
            "experience", EXPERIENCE_BLOCK
        )
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertIn("verbatim", outcome.error)


if __name__ == "__main__":
    unittest.main()
