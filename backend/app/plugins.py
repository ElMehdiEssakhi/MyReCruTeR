"""Automatic discovery of extractor, parser and repository modules."""

from __future__ import annotations

import importlib
import pkgutil

_PACKAGES = ("app.extractors", "app.parsers", "app.repositories")
_loaded = False


def load_plugins() -> None:
    global _loaded
    if _loaded:
        return
    for package_name in _PACKAGES:
        package = importlib.import_module(package_name)
        for module in pkgutil.iter_modules(package.__path__):
            if module.name.startswith("_"):
                continue
            importlib.import_module(f"{package_name}.{module.name}")
    _loaded = True


__all__ = ["load_plugins"]
