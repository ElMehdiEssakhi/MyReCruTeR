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
                        "('documents','text_extractions','parses','profiles',"
                        "'profile_experiences','profile_education','chunks')"
                    )
                ).scalars()
            )
        for expected in (
            "uq_documents_sha256",
            "ix_documents_status",
            "uq_text_extractions_document",
            "ix_text_extractions_search",
            "uq_parses_document",
            "ix_parses_cv",
            "ix_parses_city",
            "ix_parses_skills",
            "ix_profiles_email",
            "ix_profiles_phone",
            "ix_profiles_country_city",
            "ix_profiles_name_trgm",
            "ix_profile_experiences_kind",
            "ix_profile_education_level",
            "ix_chunks_parse",
        ):
            self.assertIn(expected, names)
        # The old partial index cannot exist once document_id is unique.
        self.assertNotIn("uq_parses_one_current", names)
        self.assertNotIn("ix_embeddings_parse", names)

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

    def test_embeddings_table_is_replaced_by_chunks(self) -> None:
        with self.session() as session:
            remaining = session.execute(
                text("SELECT to_regclass('public.embeddings')")
            ).scalar()
            formatted = session.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) "
                    "FROM pg_attribute WHERE attrelid = 'chunks'::regclass "
                    "AND attname = 'embedding'"
                )
            ).scalar()
        self.assertIsNone(remaining)
        self.assertEqual(formatted, "vector(1024)")

    def test_bullet_chunks_are_allowed(self) -> None:
        with self.session() as session:
            definition = session.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_chunks_kind'"
                )
            ).scalar()
        self.assertIn("bullet", definition)

    def test_offer_chunks_table_matches_the_model(self) -> None:
        with self.session() as session:
            columns = dict(
                session.execute(
                    text(
                        "SELECT attname, format_type(atttypid, atttypmod) "
                        "FROM pg_attribute WHERE attrelid = 'offer_chunks'::regclass "
                        "AND attnum > 0 AND NOT attisdropped"
                    )
                ).all()
            )
            unique = session.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'uq_offer_chunks_offer_kind_ref'"
                )
            ).scalar()
        self.assertEqual(columns["embedding"], "vector(1024)")
        self.assertEqual(columns["text_hash"], "character varying(64)")
        self.assertIn("offer_id, kind, source_ref", unique)

    def test_offer_status_column_constraint_and_index(self) -> None:
        with self.session() as session:
            column = session.execute(
                text(
                    "SELECT column_default, is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'offers' AND column_name = 'status'"
                )
            ).one()
            definition = session.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_offers_status'"
                )
            ).scalar()
            index = session.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename = 'offers' AND indexname = 'ix_offers_status'"
                )
            ).scalar()
        self.assertIn("published", column[0])
        self.assertEqual(column[1], "NO")
        self.assertIn("draft", definition)
        self.assertIn("published", definition)
        self.assertEqual(index, "ix_offers_status")

    def test_dictionaries_and_trigram_extension_exist(self) -> None:
        with self.session() as session:
            skills = session.execute(text("SELECT count(*) FROM skills")).scalar()
            degrees = session.execute(
                text("SELECT count(*) FROM education_degree_map")
            ).scalar()
            trgm = session.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'pg_trgm'")
            ).scalar()
        self.assertGreaterEqual(skills, 40)
        self.assertGreaterEqual(degrees, 10)
        self.assertEqual(trgm, "pg_trgm")


if __name__ == "__main__":
    unittest.main()

