"""Every registered implementation must satisfy the frozen interfaces."""

from __future__ import annotations

import io
import unittest

from pypdf import PdfWriter

from app.contracts.parser import CVParser
from app.contracts.registry import (
    EXTRACTORS,
    PARSERS,
    REPOSITORIES,
    build_extractor,
    build_parser,
    build_repository,
)
from app.contracts.repository import Repository
from app.contracts.text import TextExtractor
from app.plugins import load_plugins


def _blank_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(buffer)
    return buffer.getvalue()


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_plugins()

    def test_registries_are_not_empty(self) -> None:
        self.assertTrue(EXTRACTORS.names())
        self.assertTrue(PARSERS.names())
        self.assertTrue(REPOSITORIES.names())

    def test_every_extractor_satisfies_interface(self) -> None:
        for name in EXTRACTORS.names():
            with self.subTest(extractor=name):
                implementation = build_extractor(name)
                self.assertIsInstance(implementation, TextExtractor)
                self.assertIsInstance(implementation.name, str)
                self.assertTrue(implementation.name)
                self.assertIsInstance(implementation.version, str)
                self.assertTrue(implementation.version)
                result = implementation.extract(_blank_pdf())
                self.assertIsInstance(result, dict)
                self.assertEqual(
                    set(result), {"text", "method", "warnings"}
                )
                self.assertIsInstance(result["text"], str)
                self.assertIsInstance(result["method"], str)
                self.assertIsInstance(result["warnings"], list)
                self.assertIn("empty_or_short_text", result["warnings"])

    def test_every_parser_satisfies_interface(self) -> None:
        for name in PARSERS.names():
            with self.subTest(parser=name):
                implementation = build_parser(name)
                self.assertIsInstance(implementation, CVParser)
                result = implementation.parse("")
                self.assertIsInstance(result, dict)
                self.assertIn("cv", result)
                self.assertIn("meta", result)
                result["cv"].to_dict()
                result["meta"].model_dump()

    def test_every_repository_name_builds(self) -> None:
        for name in REPOSITORIES.names():
            with self.subTest(repository=name):
                implementation = build_repository(name)
                self.assertIsInstance(implementation, Repository)
                self.assertTrue(implementation.name)
                self.assertTrue(implementation.version)

    def test_unknown_names_raise_key_error(self) -> None:
        with self.assertRaises(KeyError):
            build_extractor("does_not_exist")
        with self.assertRaises(KeyError):
            build_parser("does_not_exist")

    def test_parser_declares_identity_and_missing_fields(self) -> None:
        result = build_parser("regex_basic").parse(
            "Contact: sara.fassi@example.fr +212 6 12 34 56 78"
        )
        cv = result["cv"]
        meta = result["meta"]
        self.assertEqual(cv.identity.email, "sara.fassi@example.fr")
        self.assertEqual(cv.identity.phone_e164, "+212612345678")
        self.assertIn("identity.full_name", meta.needs_review)
        self.assertEqual(meta.parser_name, "regex_basic")
        self.assertEqual(meta.parser_version, "0.1.0")
        self.assertEqual(meta.source_by_field["identity.email"], "regex")


if __name__ == "__main__":
    unittest.main()
