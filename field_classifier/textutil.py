from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    """Minuscules sans accents, pour les comparaisons."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


_FR = set("le la les des du de et en pour avec dans une un sur au aux par "
          "chez depuis mes nos est".split())
_EN = set("the and of to in for with on at from by an is as our my "
          "was were".split())


def language(text: str) -> str:
    """'fr', 'en' ou 'mixed' d'après les mots-outils (heuristique)."""
    words = re.findall(r"[a-z]+", fold(text))
    fr = sum(w in _FR for w in words)
    en = sum(w in _EN for w in words)
    if fr + en == 0:
        return "unknown"
    share = fr / (fr + en)
    return "fr" if share >= 0.75 else "en" if share <= 0.25 else "mixed"
