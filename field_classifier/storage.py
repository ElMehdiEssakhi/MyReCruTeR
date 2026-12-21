"""Stockage restreint et autorisation d'utiliser les vrais CV."""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV = "CV_CLASSIFIER_DATA"


def outside_repo(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise SystemExit(f"Refusé : {path} est dans le dépôt Git. "
                         "Choisissez un dossier restreint en dehors.")
    return path


def data_dir() -> Path:
    value = os.environ.get(ENV)
    if not value:
        raise SystemExit(f"Définissez {ENV} (dossier restreint, hors du dépôt).")
    path = outside_repo(value)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def is_synthetic(data: Path) -> bool:
    """Vrai seulement pour un dossier créé par ``synthetic.generate``."""
    return (data / "SYNTHETIC").exists()


def require_authorization(data: Path) -> None:
    """Bloque tout traitement de vrais CV sans autorisation écrite."""
    if is_synthetic(data):
        return
    path = data / "authorization.json"
    if not path.exists():
        raise SystemExit(f"Refusé : {path} absent. Voir COMPLIANCE.md.")
    auth = json.loads(path.read_text(encoding="utf-8-sig"))
    required = ["approved_by", "approval_date", "cndp_reference", "purpose",
                "retention_until"]
    if auth.get("eu_candidates") is not False:
        required.append("gdpr_legal_basis")
    missing = [k for k in required if not str(auth.get(k, "")).strip()]
    if auth.get("approved") is not True or missing:
        raise SystemExit(f"Autorisation incomplète (approved=true requis ; "
                         f"champs manquants : {missing}).")
    if date.fromisoformat(auth["retention_until"]) < date.today():
        raise SystemExit("Durée de conservation expirée : supprimez les données.")
