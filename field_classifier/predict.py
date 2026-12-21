"""Prédiction : {field, score}. Aucune décision sur le candidat."""
from __future__ import annotations

from pathlib import Path

import joblib

from .anonymize import anonymize
from .baseline import predict_baseline
from .storage import data_dir


def classify_text(text: str, *, method: str = "model",
                  model_path: Path | None = None) -> dict:
    if not text.strip():
        return {"field": None, "score": 0.0, "method": method, "reason": "no_text"}
    clean = anonymize(text)
    if method == "baseline":
        field, score = predict_baseline(clean)
    else:
        # Ne charger que ses propres fichiers : joblib peut exécuter du code.
        model = joblib.load(model_path or data_dir() / "model" / "model.joblib")
        proba = model.predict_proba([clean])[0]
        best = proba.argmax()
        field, score = str(model.classes_[best]), float(proba[best])
    return {"field": field, "score": round(score, 3), "method": method}


def classify_file(path: str | Path, **kwargs) -> dict:
    from cv_pipeline import run

    result = run(path)
    if result.error:
        return {"field": None, "score": 0.0, "reason": result.error}
    return classify_text(result.text, **kwargs)
