"""CV domain classification at parse time (field_classifier).

``auto`` (default) uses the trained model when it loads and falls back to the
keyword baseline; ``baseline``/``model`` force one path and ``off`` skips.
Never raises: an unavailable classifier leaves the profile columns NULL and
the parse untouched.
"""
from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _root() -> Path | None:
    root = next(
        (
            parent
            for parent in Path(__file__).resolve().parents
            if (parent / "field_classifier").is_dir()
        ),
        None,
    )
    if root is None:
        logger.warning("field_classifier_missing")
        return None
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@lru_cache(maxsize=1)
def _classifier():
    root = _root()
    if root is None:
        return None
    try:
        from field_classifier.anonymize import anonymize
        from field_classifier.baseline import predict_baseline
    except Exception as exc:
        logger.warning("field_classifier_unavailable class=%s", type(exc).__name__)
        return None
    return anonymize, predict_baseline


def _model_path(root: Path, settings: Settings) -> Path:
    configured = settings.field_classifier_model.strip()
    if configured:
        return Path(configured).expanduser()
    return root / "field_classifier" / "model.joblib"


@lru_cache(maxsize=4)
def _load_model(path: str):
    try:
        import joblib

        return joblib.load(path)
    except Exception as exc:
        logger.warning(
            "field_classifier_model_unavailable path=%s class=%s",
            path,
            type(exc).__name__,
        )
        return None


def classify_text(text: str, settings: Settings) -> tuple[str | None, float | None]:
    """Return ``(field, score)`` or ``(None, None)``; never raises."""
    method = settings.field_classifier_method
    if method == "off" or not text.strip():
        return None, None
    try:
        tools = _classifier()
        if tools is None:
            return None, None
        anonymize, predict_baseline = tools
        clean = anonymize(text)
        if not clean.strip():
            return None, None
        if method in ("auto", "model"):
            root = _root()
            if root is not None:
                model = _load_model(str(_model_path(root, settings)))
                if model is not None:
                    try:
                        proba = model.predict_proba([clean])[0]
                        best = max(range(len(proba)), key=proba.__getitem__)
                        return str(model.classes_[best]), round(float(proba[best]), 3)
                    except Exception as exc:
                        logger.warning(
                            "field_classifier_model_failed class=%s",
                            type(exc).__name__,
                        )
                        if method == "model":
                            return None, None
                elif method == "model":
                    return None, None
        field, score = predict_baseline(clean)
        return str(field), round(float(score), 3)
    except Exception as exc:
        logger.warning("field_classification_failed class=%s", type(exc).__name__)
        return None, None
