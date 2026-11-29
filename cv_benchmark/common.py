"""Fonctions partagées : chemins, normalisation du texte."""
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
JSON_DIR = DATA / "json"
PDF_DIR = DATA / "pdfs"
RESULTS = ROOT / "results"
TEMPLATES = ROOT / "templates"

for d in (JSON_DIR, PDF_DIR, RESULTS):
    d.mkdir(parents=True, exist_ok=True)


def normalize(text: str) -> str:
    """Normalise pour comparer l'extraction et non la mise en forme."""
    t = unicodedata.normalize("NFKC", text or "").lower()   # ligatures (ﬁ -> fi), formes pleine chasse
    t = (t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
           .replace("–", "-").replace("—", "-").replace("\u00a0", " "))
    t = re.sub(r"[•●▪◦·►▶■□✔✓*#|]", " ", t)                 # puces et symboles de markdown / tableaux
    t = re.sub(r"(?m)^\s*[-_=:]{3,}\s*$", " ", t)           # lignes de séparation markdown
    t = re.sub(r"(?<!\S)-+(?!\S)", " ", t)                   # tirets isolés (séparateurs de dates)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def digits(text: str) -> str:
    return re.sub(r"\D", "", text or "")
