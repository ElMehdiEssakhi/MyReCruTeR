"""OCR cache for the real-CV images.

The ``real_cvs`` folder ships images, not text. This module extracts the text
once with :func:`cv_pipeline.run` and caches it to ``llm_parse/benchmark/texts``
so every model sees the exact same input and reruns cost nothing.

The cache is the input contract of the benchmark: edit a ``.txt`` file by hand
to test a different text without touching the OCR pipeline.
"""
from __future__ import annotations

from pathlib import Path

from .config import TEXT_DIR, image_for


def text_path(cv_id: str) -> Path:
    return TEXT_DIR / f"{cv_id}.txt"


def load_text(cv_id: str, *, refresh: bool = False) -> tuple[str, str]:
    """Return ``(text, source)`` for a CV, extracting it if it is not cached.

    ``source`` is ``"cache"`` or ``"ocr"`` so the run log can say where the
    text came from. A cached empty file is treated as missing.
    """
    path = text_path(cv_id)
    if path.exists() and not refresh:
        text = path.read_text(encoding="utf-8")
        if text.strip():
            return text, "cache"

    image = image_for(cv_id)
    if image is None:
        raise FileNotFoundError(
            f"No image for {cv_id} in cv_benchmark/real_cvs "
            f"(expected {cv_id.split('_')[-1]}.jpg/webp/png)"
        )

    from cv_pipeline import run  # local import: OCR deps are heavy

    result = run(image)
    if not result.text.strip():
        raise RuntimeError(
            f"OCR returned no text for {image} (route={result.route}, "
            f"error={result.error})"
        )
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(result.text, encoding="utf-8")
    return result.text, "ocr"
