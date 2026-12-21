"""Classification du domaine d'un CV (preuve de concept).

Étape ajoutée APRÈS l'extraction de texte. Ne modifie ni l'extraction ni le
parsing, et ne rejette aucun candidat : sortie = domaine + score.
"""
from .predict import classify_file, classify_text

__all__ = ["classify_file", "classify_text"]
