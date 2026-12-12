"""Configuration for the local LLM benchmark.

Models and CVs are plain data so adding a candidate is one line: append a
:class:`ModelSpec` to :data:`DEFAULT_MODELS` (or pass ``--models`` on the CLI).
Every model runs through the exact same prompt, schema, and evaluator, so the
only thing that changes between rows is the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL_CVS = ROOT / "cv_benchmark" / "real_cvs"
GOLD_DIR = ROOT / "cv_benchmark" / "real_cvs_gold_jsons"
HERE = Path(__file__).resolve().parent
TEXT_DIR = HERE / "texts"
RESULT_DIR = HERE / "results"

# The five real CVs selected for the first benchmark (1.jpg .. 5.jpg).
# All have a gold JSON; the mapping is cv_00N -> N.<ext>.
DEFAULT_CVS = ("cv_001", "cv_002", "cv_003", "cv_004", "cv_005")


@dataclass(frozen=True)
class ModelSpec:
    """One Ollama model under test plus its generation settings.

    ``think=False`` is the default because extraction does not need reasoning
    and a small thinking model can otherwise burn the whole output budget in
    ``message.thinking`` and return empty ``content``. Set ``think=None`` to
    use Ollama's default (thinking on for reasoning models).
    """

    name: str
    think: bool | None = False
    temperature: float = 0.0
    num_ctx: int = 8192
    num_predict: int = 4096
    timeout: float = 900.0

    @property
    def label(self) -> str:
        return self.name


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("gemma3:1b"),
    ModelSpec("qwen2.5:1.5b"),
    ModelSpec("qwen3.5:4b", think=False),
)


def image_for(cv_id: str) -> Path | None:
    """Return the image for ``cv_001`` -> ``real_cvs/1.<ext>``."""
    try:
        number = str(int(cv_id.split("_")[-1]))
    except ValueError:
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"):
        path = REAL_CVS / f"{number}{ext}"
        if path.exists():
            return path
    return None


def gold_for(cv_id: str) -> Path | None:
    path = GOLD_DIR / f"{cv_id}.json"
    return path if path.exists() else None
