"""The chunk embedding job: bge-m3, CLS pooling, idempotent."""

from __future__ import annotations

import unittest

from sqlalchemy import select

from app.models import EMBEDDING_DIMENSIONS, Chunk
from app.services.embeddings import (
    EMBEDDING_MODEL,
    Encoder,
    EmbeddingError,
    embed_chunks,
    encode_texts,
)
from tests.base import DatabaseTestCase
from tests.test_normalize import CV, seed_parse


class FakeEncoder:
    """Stands in for ``Encoder``: no download and no model load."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.batches.append(list(texts))
        return [
            [float(index + 1)] * EMBEDDING_DIMENSIONS
            for index, _ in enumerate(texts)
        ]


class EncodeTests(unittest.TestCase):
    def test_wrong_dimension_is_an_error(self) -> None:
        class ShortEncoder:
            def encode(self, texts, **kwargs):
                return [[0.0] * 10 for _ in texts]

        with self.assertRaises(EmbeddingError):
            encode_texts(["Python"], encoder=ShortEncoder())

    def test_empty_input_needs_no_model(self) -> None:
        self.assertEqual(encode_texts([], encoder=object()), [])


class _FakeTokenizer:
    """One token per whitespace word; mirrors the real shapes."""

    def __call__(
        self,
        texts,
        *,
        padding=True,
        truncation=True,
        return_tensors=None,
        add_special_tokens=True,
    ):
        import torch

        batch = [texts] if isinstance(texts, str) else list(texts)
        ids = [list(range(1, len(text.split()) + 1)) for text in batch]
        if return_tensors is None:
            return {"input_ids": ids[0]}
        width = max((len(row) for row in ids), default=0)
        padded = [row + [0] * (width - len(row)) for row in ids]
        mask = [[1] * len(row) + [0] * (width - len(row)) for row in ids]
        return {
            "input_ids": torch.tensor(padded),
            "attention_mask": torch.tensor(mask),
        }


class _FakeModel:
    """Hidden state where only the CLS token carries the second component.

    Mean pooling would spread it over every token and divide it by the
    sequence length, so the resulting vector tells the two apart.
    """

    def __init__(self) -> None:
        self.evaluated = False

    def eval(self):
        self.evaluated = True
        return self

    def __call__(self, input_ids=None, attention_mask=None, **kwargs):
        import torch
        from types import SimpleNamespace

        batch, width = input_ids.shape
        hidden = torch.zeros(batch, width, 8)
        hidden[:, :, 0] = 1.0
        hidden[:, 0, 1] = 3.0
        return SimpleNamespace(last_hidden_state=hidden)


class EncoderTests(unittest.TestCase):
    """The bge-m3 wrapper without weights: guard, eval mode and CLS pooling."""

    def _encoder(self, max_tokens: int = 8) -> Encoder:
        return Encoder(
            max_tokens=max_tokens,
            tokenizer=_FakeTokenizer(),
            model=_FakeModel(),
        )

    def test_oversized_text_raises_instead_of_truncating(self) -> None:
        encoder = self._encoder(max_tokens=3)
        with self.assertRaises(EmbeddingError):
            encoder.encode(["un deux trois quatre"])

    def test_model_is_switched_to_eval(self) -> None:
        model = _FakeModel()
        Encoder(max_tokens=8, tokenizer=_FakeTokenizer(), model=model)
        self.assertTrue(model.evaluated)

    def test_cls_pooling_is_unit_length_and_deterministic(self) -> None:
        encoder = self._encoder()
        [first] = encoder.encode(["un deux"])
        [second] = encoder.encode(["un deux"])
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(value * value for value in first), 1.0, places=6)
        # CLS pooling keeps the second component; mean pooling would not.
        self.assertGreater(first[1], 0.9)
        self.assertLess(first[0], 0.4)


class EmbeddingJobTests(DatabaseTestCase):
    def test_fills_every_chunk_and_is_idempotent(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()

            stats = embed_chunks(session, encoder=encoder)
            session.commit()

            self.assertEqual((stats.selected, stats.embedded), (7, 7))
            chunks = session.scalars(
                select(Chunk).where(Chunk.parse_id == parse.id)
            ).all()
            self.assertEqual(len(chunks), 7)
            for chunk in chunks:
                self.assertEqual(len(chunk.embedding), EMBEDDING_DIMENSIONS)
                self.assertEqual(chunk.model_name, EMBEDDING_MODEL)
                self.assertIsNotNone(chunk.embedded_at)
            self.assertEqual(len(encoder.batches), 1)

            # Nothing is stale, so a second run selects nothing.
            batches = list(encoder.batches)
            again = embed_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual((again.selected, again.embedded), (0, 0))
            self.assertEqual(encoder.batches, batches)

            # force re-encodes the same rows.
            forced = embed_chunks(session, encoder=encoder, force=True)
            session.commit()
            self.assertEqual(forced.embedded, 7)

    def test_batching_limit_and_parse_scope(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            first = seed_parse(session, CV, self.settings)
            second = seed_parse(session, CV, self.settings)
            session.commit()

            stats = embed_chunks(
                session, encoder=encoder, batch_size=2, limit=3
            )
            session.commit()
            self.assertEqual(stats.embedded, 3)
            self.assertEqual([len(batch) for batch in encoder.batches], [2, 1])

            rest = embed_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual(rest.embedded, 14 - 3)

            scoped = embed_chunks(
                session, parse_id=first.id, encoder=encoder, force=True
            )
            session.commit()
            self.assertEqual(
                scoped.selected,
                len(
                    session.scalars(
                        select(Chunk.id).where(Chunk.parse_id == first.id)
                    ).all()
                ),
            )
            self.assertNotEqual(
                session.scalars(
                    select(Chunk.model_name)
                    .where(Chunk.parse_id == second.id)
                    .limit(1)
                ).one(),
                None,
            )
