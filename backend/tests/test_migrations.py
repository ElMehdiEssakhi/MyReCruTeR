"""Verify the Alembic schema: pgvector, generated tsvector and indexes."""

from __future__ import annotations

import unittest

from sqlalchemy import text

from tests.base import DatabaseTestCase


class MigrationTests(DatabaseTestCase):
    def test_pgvector_extension_exists(self) -> None:
        with self.session() as session:
            extension = session.execute(
                text(
                    "SELECT extname FROM pg_extension WHERE extname = 'vector'"
                )
            ).scalar()
            self.assertEqual(extension, "vector")

    def test_search_vector_is_generated(self) -> None:
        with self.session() as session:
            row = session.execute(
                text(
                    "SELECT is_generated FROM information_schema.columns "
                    "WHERE table_name = 'text_extractions' "
                    "AND column_name = 'search_vector'"
                )
            ).scalar()
            self.assertEqual(row, "ALWAYS")

    def test_required_indexes_exist(self) -> None:
        with self.session() as session:
            names = set(
                session.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE tablename IN "
                        "('documents','text_extractions','parses','embeddings')"
                    )
                ).scalars()
            )
        for expected in (
            "uq_documents_sha256",
            "ix_documents_status",
            "ix_text_extractions_search",
            "ix_parses_cv",
            "ix_parses_city",
            "ix_parses_skills",
            "uq_parses_one_current",
            "ix_embeddings_parse",
        ):
            self.assertIn(expected, names)

    def test_sha256_is_accepted_twice_only_once(self) -> None:
        from uuid import uuid4

        with self.session() as session:
            session.execute(
                text(
                    "INSERT INTO documents (id, sha256, original_filename, "
                    "source_path, status, received_at) VALUES "
                    "(:id, 'duplicate-check', 'a.pdf', '/a.pdf', 'new', now())"
                ),
                {"id": str(uuid4())},
            )
            session.commit()
            with self.assertRaises(Exception):
                session.execute(
                    text(
                        "INSERT INTO documents (id, sha256, original_filename, "
                        "source_path, status, received_at) VALUES "
                        "(:id, 'duplicate-check', 'b.pdf', '/b.pdf', 'new', now())"
                    ),
                    {"id": str(uuid4())},
                )
                session.commit()
            session.rollback()

    def test_embeddings_vector_dimension(self) -> None:
        with self.session() as session:
            formatted = session.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) "
                    "FROM pg_attribute WHERE attrelid = 'embeddings'::regclass "
                    "AND attname = 'vector'"
                )
            ).scalar()
        self.assertEqual(formatted, "vector(768)")


if __name__ == "__main__":
    unittest.main()

