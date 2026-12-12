"""Orchestration : analyser, router, extraire, journaliser.

Usage programmatique :

    from cv_pipeline import run
    result = run("cv.pdf")        # ou "cv.jpg", "cv.png", "cv.webp"
    print(result.route, result.chars)
    open("cv.txt", "w", encoding="utf-8").write(result.text)

Le routage est dynamique : il est recalculé pour chaque document à partir de ses
mesures (voir ``detect.py``), puis corrigé après coup si l'extraction rend un
texte manifestement vide. Une image n'a pas de couche texte : elle part
directement en OCR.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .detect import Analysis, analyze
from .extractors import EXTRACTORS

Route = Literal["digital", "ocr"]
ROUTES: tuple[str, ...] = ("digital", "ocr")

# En dessous, l'extraction est considérée comme ratée et on escalade.
MIN_USABLE_CHARS = 50
# Ordre d'escalade : une lib de couche texte ne peut pas lire une page image,
# donc on finit toujours par l'OCR.
_ESCALATION = {"digital": "ocr", "ocr": None}


@dataclass
class Result:
    path: Path
    route: Route
    requested_route: Route
    kind: str
    reason: str
    text: str
    chars: int
    seconds: float
    fallbacks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    evidence: dict = field(default_factory=dict)

    def to_dict(self, *, with_text: bool = False) -> dict:
        data = asdict(self)
        data["path"] = str(self.path)
        if not with_text:
            data.pop("text")
        return data


def run(path: str | Path, *, force: Route | None = None,
        analysis: Analysis | None = None) -> Result:
    """Analyse, route et extrait un document. Ne lève pas : l'erreur est dans le résultat.

    Accepte un PDF ou un fichier image (`.jpg`, `.png`, `.webp`, `.tif`…). Une
    image est toujours routée vers ``ocr`` ; ``force="digital"`` sur une image
    échoue proprement puis escalade vers ``ocr``.
    """
    path = Path(path)
    started = time.perf_counter()
    analysis = analysis or analyze(path)
    route: str = force or analysis.route
    fallbacks: list[str] = []
    notes: list[str] = []
    error: str | None = None
    text = ""

    while route:
        try:
            text = EXTRACTORS[route](path)        # type: ignore[index]
            problem = None
        except Exception as exc:                  # noqa: BLE001 - on journalise
            text, problem = "", f"{type(exc).__name__}: {exc}"

        if len(text) >= MIN_USABLE_CHARS:
            break

        notes.append(f"{route}: {problem or f'texte vide ({len(text)} caractères)'}")
        nxt = _ESCALATION.get(route)
        if not nxt:
            error = notes[-1]
            break
        fallbacks.append(route)
        route = nxt

    return Result(
        path=path,
        route=route,                              # type: ignore[arg-type]
        requested_route=(force or analysis.route),  # type: ignore[arg-type]
        kind=analysis.kind,
        reason=analysis.reason,
        text=text,
        chars=len(text),
        seconds=round(time.perf_counter() - started, 2),
        fallbacks=fallbacks,
        notes=notes,
        error=error,
        evidence=analysis.evidence,
    )


def classify(paths: list[Path]) -> list[Analysis]:
    """Routage seul, sans extraction (rapide, utile pour auditer les seuils)."""
    return [analyze(path) for path in paths]
