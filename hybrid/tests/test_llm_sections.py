"""NuExtract prompt, output parsing, Pydantic validation and retry tests."""
from __future__ import annotations

import json
import unittest

from hybrid.llm_sections import (
    GenerateResponse,
    SectionLLM,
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
        outcome = llm.extract("experience", "Dev chez OCP")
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
        outcome = SectionLLM(client=client).extract("experience", "Dev")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.calls, 2)
        self.assertEqual(outcome.payload["bullets"], ["ok"])


if __name__ == "__main__":
    unittest.main()
