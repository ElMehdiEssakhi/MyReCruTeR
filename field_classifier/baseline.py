"""Référence par mots-clés sur les intitulés de poste et les compétences.

Listes écrites a priori, AVANT tout accès à de vrais CV. Ne les ajustez pas
après avoir vu les résultats : sinon la comparaison est biaisée. Le rapport
enregistre l'empreinte de ce fichier.
"""
from __future__ import annotations

import re

from syntax import parse_document

from .classes import OTHER
from .textutil import fold

KEYWORDS: dict[str, list[str]] = {
    "tech": [
        "developpeur", "developer", "software", "devops", "informatique",
        "data engineer", "data analyst", "data scientist", "full stack",
        "backend", "frontend", "cybersecurite", "cybersecurity",
        "administrateur systeme", "system administrator", "network",
        "reseaux", "python", "java", "javascript", "sql", "docker", "react",
        "linux", "kubernetes", "machine learning"],
    "finance": [
        "comptable", "comptabilite", "accountant", "accounting", "finance",
        "financier", "financial", "audit", "auditeur", "auditor", "tresorerie",
        "treasury", "controleur de gestion", "financial controller", "fiscal",
        "ifrs", "analyse financiere", "budgetisation", "budgeting", "sage"],
    "hr": [
        "ressources humaines", "human resources", "rh", "hr", "recruteur",
        "recruiter", "recrutement", "recruitment", "talent acquisition",
        "gestion de la paie", "gestionnaire de paie", "payroll", "sirh",
        "onboarding", "sourcing", "droit du travail"],
    "sales_marketing": [
        "commercial", "sales", "vente", "ventes", "business developer",
        "business development", "marketing", "account manager", "seo",
        "community manager", "crm", "prospection", "negociation",
        "e-commerce", "communication digitale", "brand"],
    "logistics": [
        "logistique", "logistics", "supply chain", "approvisionnement",
        "procurement", "acheteur", "buyer", "achats", "purchasing",
        "entrepot", "warehouse", "transport", "magasinier", "stock",
        "inventory", "douane", "customs", "incoterms", "wms"],
    "engineering": [
        "ingenieur mecanique", "mechanical engineer", "genie civil",
        "civil engineer", "ingenieur electrique", "electrical engineer",
        "genie industriel", "industrial engineer", "maintenance",
        "production", "qualite", "quality", "autocad", "solidworks",
        "chantier", "lean", "automatisme", "btp", "hse"],
}
_PATTERNS = {c: [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in words]
             for c, words in KEYWORDS.items()}


def predict_baseline(text: str) -> tuple[str, float]:
    data = parse_document(text).data
    titles = [e.get("title") or "" for e in data["experiences"]]
    skills = [str(s) for s in data["skills"]]
    head = text.splitlines()[:5]  # le titre du CV est souvent en tête
    strong, weak = fold("\n".join(titles + head)), fold("\n".join(skills))
    if not titles and not skills:  # parsing sans résultat : texte entier
        weak = fold(text)
    scores = {c: sum(3 * bool(p.search(strong)) + bool(p.search(weak))
                     for p in ps) for c, ps in _PATTERNS.items()}
    best, second = sorted(scores.values(), reverse=True)[:2]
    if best < 2 or best == second:
        return OTHER, 0.0
    return max(scores, key=scores.get), best / sum(scores.values())
