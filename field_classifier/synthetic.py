"""CV fictifs pour les tests de régression. JAMAIS une mesure de précision."""
from __future__ import annotations

import random
from pathlib import Path

from .data import FIELDS, write_csv

PROFILES = {
    "tech": (["Développeur Backend", "Software Developer"],
             ["Python", "SQL", "Docker", "Linux", "React", "Java"]),
    "finance": (["Comptable", "Financial Auditor"],
                ["IFRS", "Sage", "Audit", "Budgeting", "Treasury", "Excel"]),
    "hr": (["Chargé de recrutement", "HR Officer"],
           ["Sourcing", "Onboarding", "SIRH", "Payroll", "Recrutement", "Excel"]),
    "sales_marketing": (["Commercial", "Marketing Manager"],
                        ["CRM", "SEO", "Prospection", "Sales", "Brand", "Excel"]),
    "logistics": (["Responsable logistique", "Supply Chain Coordinator"],
                  ["WMS", "Transport", "Inventory", "Incoterms", "Stock", "Excel"]),
    "engineering": (["Ingénieur mécanique", "Civil Engineer"],
                    ["AutoCAD", "SolidWorks", "Maintenance", "Lean", "HSE", "Excel"]),
    "other": (["Infirmier", "Teacher"],
              ["Soins", "Teaching", "Pédagogie", "Patients", "Classroom", "Excel"]),
}


def generate(data: Path, per_class: int = 8, seed: int = 0) -> None:
    if (data / "labels.csv").exists() and not (data / "SYNTHETIC").exists():
        raise SystemExit("Refusé : ce dossier contient déjà d'autres données.")
    rng = random.Random(seed)
    (data / "texts").mkdir(parents=True, exist_ok=True)
    (data / "SYNTHETIC").write_text("test data\n", encoding="utf-8")
    rows = []
    for label, (titles, skills) in PROFILES.items():
        for i in range(per_class):
            fr = i % 2 == 0
            title = titles[0 if fr else 1]
            chosen = ", ".join(rng.sample(skills, 4))
            exp, sk = (("Expérience professionnelle", "Compétences") if fr
                       else ("Work experience", "Skills"))
            text = (f"{title}\n{exp}\n{title} - Société {rng.randint(1, 99)}\n"
                    f"01/{rng.randint(2015, 2022)} - 12/2024\n{sk}\n{chosen}\n")
            cid = f"syn_{label}_{i:02d}"
            (data / "texts" / f"{cid}.txt").write_text(text, encoding="utf-8")
            rows.append(dict(zip(FIELDS, [cid, label, "fr" if fr else "en",
                                          "yes", "synthetic"])))
    write_csv(data / "labels.csv", rows, FIELDS)
