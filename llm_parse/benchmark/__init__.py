"""Local LLM benchmark for text -> CV JSON (Ollama, real CV images)."""
from .config import DEFAULT_CVS, DEFAULT_MODELS, ModelSpec
from .run import main

__all__ = ["DEFAULT_CVS", "DEFAULT_MODELS", "ModelSpec", "main"]
