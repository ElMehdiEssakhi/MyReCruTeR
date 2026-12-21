"""Classification du domaine d'un CV (preuve de concept).

Étape ajoutée APRÈS l'extraction de texte. Ne modifie ni l'extraction ni le
parsing, et ne rejette aucun candidat : sortie = domaine + score.
"""
__all__ = ["classify_file", "classify_text"]


def __getattr__(name: str):
    # Import paresseux : le backend n'importe que ``anonymize``/``baseline``
    # (sans joblib) tant que le modèle entraîné n'est pas branché.
    if name in __all__:
        from . import predict

        return getattr(predict, name)
    raise AttributeError(name)
