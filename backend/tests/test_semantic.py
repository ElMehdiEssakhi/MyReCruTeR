"""Semantic matching: pure scoring, offer chunk sync and the cascade rules.

The scoring tests are model-free (plain arrays); the database tests use
``FakeEncoder`` and a hand-built offer, so nothing here downloads bge-m3.
"""

from __future__ import annotations

import unittest
import uuid

import numpy as np
from sqlalchemy import delete, func, select

from app.models import Chunk, Offer, OfferChunk, Profile
from app.services import semantic
from app.services.embeddings import (
    EMBEDDING_MODEL,
    EmbeddingError,
    embed_chunks,
    embed_offer_chunks,
)
from app.services.offers import create_offer, offer_chunk_specs, sync_offer_chunks
from tests.base import DatabaseTestCase
from tests.test_embeddings import FakeEncoder
from tests.test_normalize import CV, seed_parse

OFFER_TEXT = """Data Engineer (H/F)

Nous recherchons un data engineer pour construire des pipelines de données fiables.

Responsabilités :
- Concevoir des entrepôts de données analytiques
- Maintenir les pipelines de production
"""

DESCRIPTION = "Construire des pipelines de données avec Python."
RESPONSIBILITIES = [
    "Concevoir des entrepôts de données analytiques",
    "Maintenir les pipelines de production",
]

LINEAR_CONFIG = {
    "top_k": 2,
    "evidence_threshold": 0.5,
    "weights": {"title": 0.10, "summary": 0.30, "responsibility": 1.0},
    "lo": {"title": 0.0, "summary": 0.0, "responsibility": 0.0},
    "hi": {"title": 1.0, "summary": 1.0, "responsibility": 1.0},
}


def _requirement(kind: str = "responsibility") -> semantic.Requirement:
    return semantic.Requirement(kind, "une exigence", "responsibility:0", 1.0)


def seed_offer(session, **overrides) -> Offer:
    payload = {
        "description": DESCRIPTION,
        "responsibilities": list(RESPONSIBILITIES),
    }
    payload.update(overrides)
    offer = Offer(
        text_hash=uuid.uuid4().hex,
        title="Data Engineer",
        company="Example",
        contract="cdi",
        location="Casablanca",
        raw_text="seeded offer",
        offer=payload,
        meta={},
        parser_name="test",
        parser_version="0.4",
        schema_version="1",
    )
    session.add(offer)
    session.flush()
    sync_offer_chunks(session, offer)
    return offer


def offer_chunks(session, offer: Offer) -> list[OfferChunk]:
    return list(
        session.scalars(
            select(OfferChunk)
            .where(OfferChunk.offer_id == offer.id)
            .order_by(OfferChunk.source_ref)
        )
    )


class SemanticScoringTests(unittest.TestCase):
    """Pure functions: no database, no model, no network."""

    def test_offer_requirements_are_the_free_text_units_only(self) -> None:
        requirements = semantic.offer_requirements(
            {
                "title": "Data Engineer",
                "description": "Construire des pipelines. Piloter la qualité.",
                "responsibilities": ["Maintenir la production"],
                # Never scored by vector: these are exact-match constraints.
                "required_skills": ["Python"],
                "preferred_skills": ["SQL"],
            }
        )
        self.assertEqual(
            [(item.kind, item.source_ref) for item in requirements],
            [
                ("title", "title"),
                ("summary", "description:0"),
                ("summary", "description:1"),
                ("responsibility", "responsibility:0"),
            ],
        )
        self.assertTrue(all(not item.must_have for item in requirements))

    def test_top_k_is_the_mean_of_the_best_cosines(self) -> None:
        req = np.array([[1.0, 0.0]])
        chunk = np.array([[1.0, 0.0], [2.0**-0.5, 2.0**-0.5]])
        best = semantic.score_requirements(
            req,
            chunk,
            ["a", "a"],
            requirements=[_requirement()],
            top_k=1,
            config=LINEAR_CONFIG,
        )
        two = semantic.score_requirements(
            req,
            chunk,
            ["a", "a"],
            requirements=[_requirement()],
            top_k=2,
            config=LINEAR_CONFIG,
        )
        self.assertAlmostEqual(best["a"][0].score, 1.0)
        self.assertAlmostEqual(two["a"][0].score, (1.0 + 2.0**-0.5) / 2)
        # One chunk fewer than top_k is a mean over what exists, not an error.
        single = semantic.score_requirements(
            req,
            chunk[:1],
            ["a"],
            requirements=[_requirement()],
            config=LINEAR_CONFIG,
        )
        self.assertAlmostEqual(single["a"][0].score, 1.0)

    def test_coverage_clips_to_the_unit_interval(self) -> None:
        config = {"lo": {"responsibility": 0.3}, "hi": {"responsibility": 0.7}}
        self.assertEqual(semantic.coverage(0.1, "responsibility", config), 0.0)
        self.assertEqual(semantic.coverage(0.9, "responsibility", config), 1.0)
        self.assertAlmostEqual(semantic.coverage(0.5, "responsibility", config), 0.5)
        with self.assertRaises(ValueError):
            semantic.coverage(
                0.5,
                "responsibility",
                {"lo": {"responsibility": 1}, "hi": {"responsibility": 1}},
            )

    def test_evidence_flag_follows_the_threshold(self) -> None:
        req = np.array([[1.0, 0.0]])
        chunk = np.array([[2.0**-0.5, 2.0**-0.5]])  # cosine 0.707 with lo/hi 0/1
        config = {**LINEAR_CONFIG, "evidence_threshold": 0.8}
        match = semantic.score_requirements(
            req, chunk, ["a"], requirements=[_requirement()], config=config
        )["a"][0]
        self.assertFalse(match.evidenced)
        config = {**LINEAR_CONFIG, "evidence_threshold": 0.5}
        match = semantic.score_requirements(
            req, chunk, ["a"], requirements=[_requirement()], config=config
        )["a"][0]
        self.assertTrue(match.evidenced)

    def test_scoring_is_deterministic(self) -> None:
        req = np.array([[1.0, 0.0], [0.0, 1.0]])
        chunk = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        requirements = [
            _requirement("title"),
            _requirement("responsibility"),
        ]
        first = semantic.score_requirements(
            req, chunk, ["a", "b", "b"], requirements=requirements, config=LINEAR_CONFIG
        )
        second = semantic.score_requirements(
            req, chunk, ["a", "b", "b"], requirements=requirements, config=LINEAR_CONFIG
        )
        self.assertEqual(
            [(m.requirement.kind, m.score, m.chunk_indices) for m in first["b"]],
            [(m.requirement.kind, m.score, m.chunk_indices) for m in second["b"]],
        )
        # Ties break on the lower chunk index: both chunks are equally far
        # from the title vector, so the ranking is still stable.
        self.assertEqual(first["b"][0].chunk_indices, (2, 1))
        # Mean coverage of title (0.10) and responsibility (1.0) each at 0.5.
        self.assertAlmostEqual(semantic.aggregate(first["b"]), 0.5)


class OfferChunkTests(DatabaseTestCase):
    def test_sync_creates_one_row_per_requirement(self) -> None:
        with self.session() as session:
            offer = seed_offer(session)
            specs = offer_chunk_specs(offer)
            rows = offer_chunks(session, offer)
            session.commit()

            self.assertEqual(
                [kind for kind, _ref, _text in specs],
                ["title", "summary", "responsibility", "responsibility"],
            )
            self.assertEqual(
                [row.source_ref for row in rows],
                sorted(ref for _kind, ref, _text in specs),
            )
            for row in rows:
                self.assertIsNone(row.embedding)
                self.assertEqual(len(row.text_hash), 64)

    def test_reparse_clears_only_changed_units(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            offer = seed_offer(session)
            first = embed_offer_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual((first.selected, first.embedded), (4, 4))

            offer.offer = {**offer.offer, "description": "Piloter la plateforme."}
            stats = sync_offer_chunks(session, offer)
            session.commit()
            self.assertEqual(
                (stats.created, stats.updated, stats.unchanged, stats.deleted),
                (0, 1, 3, 0),
            )

            cleared = [
                row.source_ref
                for row in offer_chunks(session, offer)
                if row.embedding is None
            ]
            self.assertEqual(cleared, ["description:0"])

            # The next run re-embeds exactly that unit and nothing else.
            again = embed_offer_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual((again.selected, again.embedded), (1, 1))
            self.assertEqual(again.skipped, 0)

    def test_removed_units_are_deleted(self) -> None:
        with self.session() as session:
            offer = seed_offer(session)
            offer.offer = {
                **offer.offer,
                "responsibilities": [RESPONSIBILITIES[0]],
            }
            stats = sync_offer_chunks(session, offer)
            session.commit()

            self.assertEqual(stats.deleted, 1)
            self.assertEqual(
                [row.source_ref for row in offer_chunks(session, offer)],
                ["description:0", "responsibility:0", "title"],
            )

    def test_deleting_an_offer_cascades_to_its_chunks(self) -> None:
        with self.session() as session:
            offer = seed_offer(session)
            session.commit()
            self.assertEqual(len(offer_chunks(session, offer)), 4)

            session.execute(delete(Offer).where(Offer.id == offer.id))
            session.commit()
            self.assertEqual(
                session.scalar(select(func.count()).select_from(OfferChunk)), 0
            )

    def test_deleting_a_profile_cascades_to_bullet_chunks(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()
            embed_chunks(session, encoder=encoder, parse_id=parse.id)
            session.commit()

            bullets = session.scalar(
                select(func.count())
                .select_from(Chunk)
                .where(Chunk.parse_id == parse.id, Chunk.kind == "bullet")
            )
            self.assertEqual(bullets, 2)

            session.execute(delete(Profile).where(Profile.parse_id == parse.id))
            session.commit()
            remaining = session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.parse_id == parse.id)
            )
            self.assertEqual(remaining, 0)

    def test_embed_job_keeps_rows_on_the_current_model(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            offer = seed_offer(session)
            embed_offer_chunks(session, encoder=encoder)
            session.commit()

            rows = offer_chunks(session, offer)
            for row in rows:
                self.assertEqual(row.model_name, EMBEDDING_MODEL)
                self.assertEqual(len(row.embedding), 1024)

            # Nothing is stale, so a second run selects nothing.
            again = embed_offer_chunks(session, encoder=encoder)
            self.assertEqual((again.selected, again.embedded), (0, 0))


class BrokenEncoder:
    """Fails like an unavailable model: the offer must survive."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def encode(self, texts, **kwargs):
        raise EmbeddingError("embedding_unavailable")


class CreateOfferEmbedTests(DatabaseTestCase):
    """``create_offer(embed=...)``: inline vectors, best effort, never fatal."""

    def test_units_are_embedded_only_when_asked(self) -> None:
        with self.session() as session:
            outcome = create_offer(session, OFFER_TEXT)
            rows = offer_chunks(session, outcome.offer)
            self.assertTrue(rows)
            self.assertTrue(all(row.embedding is None for row in rows))

        with self.session() as session:
            embedded = create_offer(
                session, OFFER_TEXT + "\n\nContrat : CDI.",
                embed=True, encoder=FakeEncoder(),
            )
            rows = offer_chunks(session, embedded.offer)
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row.model_name, EMBEDDING_MODEL)
                self.assertEqual(len(row.embedding), 1024)

    def test_repost_fills_missing_units(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            first = create_offer(session, OFFER_TEXT)
            self.assertTrue(
                all(row.embedding is None for row in offer_chunks(session, first.offer))
            )

        with self.session() as session:
            again = create_offer(session, OFFER_TEXT, embed=True, encoder=encoder)
            self.assertTrue(again.duplicate)
            rows = offer_chunks(session, again.offer)
            self.assertTrue(rows)
            self.assertTrue(all(row.embedding is not None for row in rows))

    def test_model_failure_keeps_the_offer(self) -> None:
        with self.session() as session:
            outcome = create_offer(
                session, OFFER_TEXT, embed=True, encoder=BrokenEncoder()
            )
            self.assertFalse(outcome.duplicate)
            rows = offer_chunks(session, outcome.offer)
            self.assertTrue(rows)
            self.assertTrue(all(row.embedding is None for row in rows))


if __name__ == "__main__":
    unittest.main()
