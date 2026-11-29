"""Étape 1 : génère des CV synthétiques en JSON (= la vérité terrain).

Usage : python 01_generate_data.py --n 30 --seed 42
"""
import argparse
import json
import random
import unicodedata

from common import JSON_DIR

LABELS = {
    "fr": dict(summary="Profil", experience="Expérience professionnelle", education="Formation",
               skills="Compétences", languages="Langues", certifications="Certifications",
               contact="Contact", present="Présent"),
    "en": dict(summary="Summary", experience="Work Experience", education="Education",
               skills="Skills", languages="Languages", certifications="Certifications",
               contact="Contact", present="Present"),
}
MONTHS = {
    "fr": ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août",
           "Septembre", "Octobre", "Novembre", "Décembre"],
    "en": ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"],
}
MA_FIRST = ["Sara", "Yassine", "Imane", "Mehdi", "Salma", "Othmane", "Khadija", "Amine", "Hajar",
            "Youssef", "Zineb", "Reda", "Meryem", "Anas", "Nada", "Soufiane", "Ghita", "Hamza"]
MA_LAST = ["Benali", "El Idrissi", "Alaoui", "Bennani", "Tazi", "Chraibi", "Berrada", "Lahlou",
           "Fassi", "Amrani", "Ouazzani", "Mansouri", "Naciri", "Kettani", "Zahidi", "Benjelloun"]
CITIES = [("Casablanca", "Maroc"), ("Rabat", "Maroc"), ("Tanger", "Maroc"), ("Marrakech", "Maroc"),
          ("Fès", "Maroc"), ("Agadir", "Maroc"), ("Paris", "France"), ("Lyon", "France")]
COMPANIES = ["OCP Group", "Maroc Telecom", "Attijariwafa Bank", "CDG Capital", "Inwi", "Capgemini Maroc",
             "Sopra Steria", "Orange Business", "Dell Technologies", "Jumia", "Yassir", "Lydec",
             "BMCE Bank", "Akdital", "Deloitte Maroc", "HPS Switch"]
INSTITUTIONS = ["ENSIAS", "INPT", "EMI", "ENCG Casablanca", "Université Hassan II", "ESITH",
                "HEM Business School", "UM6P", "Université Mohammed V", "ENSA Marrakech"]

PROFILES = {
    "data": dict(
        titles=["Data Engineer", "Data Scientist", "Data Analyst", "Ingénieur Big Data"],
        skills=["Python", "SQL", "Spark", "Airflow", "Pandas", "scikit-learn", "Power BI", "Docker",
                "PostgreSQL", "Kafka", "TensorFlow", "Tableau", "dbt", "Git"]),
    "web": dict(
        titles=["Développeur Full Stack", "Développeur Backend", "Frontend Developer", "Ingénieur Logiciel"],
        skills=["JavaScript", "TypeScript", "React", "Node.js", "Java", "Spring Boot", "Django",
                "FastAPI", "Docker", "MongoDB", "PostgreSQL", "Git", "Angular", "C++"]),
    "finance": dict(
        titles=["Analyste Financier", "Contrôleur de gestion", "Comptable", "Auditeur Junior"],
        skills=["Excel", "SAP", "IFRS", "Power BI", "Sage", "Budgétisation", "Reporting",
                "Analyse financière", "VBA", "SQL"]),
    "rh": dict(
        titles=["Chargé de recrutement", "Responsable RH", "Gestionnaire de paie", "HR Business Partner"],
        skills=["Recrutement", "Gestion de la paie", "SIRH", "Droit du travail", "Onboarding",
                "Formation", "Excel", "Entretiens", "Sourcing", "LinkedIn Recruiter"]),
}
DEGREES = {
    "fr": ["Diplôme d'ingénieur d'État", "Master en Informatique", "Licence Professionnelle",
           "Master en Finance", "Master en Management"],
    "en": ["Engineering Degree", "Master of Science", "Bachelor's Degree", "MBA"],
}
BULLETS = {
    "fr": ["Développement et maintenance de solutions avec {s1} et {s2}",
           "Mise en place de {s1} pour améliorer la fiabilité des livrables",
           "Collaboration avec les équipes métier pour définir les besoins",
           "Réduction de {n}% du temps de traitement grâce à {s1}",
           "Rédaction de la documentation technique et formation de {n} collaborateurs",
           "Pilotage de projets utilisant {s2} dans un contexte agile"],
    "en": ["Designed and maintained solutions using {s1} and {s2}",
           "Implemented {s1} to improve the reliability of deliverables",
           "Worked with business teams to define requirements",
           "Reduced processing time by {n}% thanks to {s1}",
           "Wrote technical documentation and trained {n} colleagues",
           "Led projects using {s2} in an agile environment"],
}
LANG_LEVELS = ["A2", "B1", "B2", "C1", "C2"]
CERTS = ["AWS Cloud Practitioner", "Scrum Master PSM I", "Google Data Analytics", "PMP",
         "Azure Fundamentals", "TOEIC 850", "DELF B2"]


def ascii_lower(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.lower().replace(" ", "")


def fmt_date(y, m, style, lang):
    if style == "slash":
        return f"{m:02d}/{y}"
    if style == "iso":
        return f"{y}-{m:02d}"
    return f"{MONTHS[lang][m - 1]} {y}"


def make_phone(rng):
    a, b, c, d = (rng.randint(10, 99) for _ in range(4))
    f = rng.choice(["intl", "local", "compact"])
    d1 = rng.choice([6, 7])
    if f == "intl":
        return f"+212 {d1} {a} {b} {c} {d}"
    if f == "local":
        return f"0{d1} {a} {b} {c} {d}"
    return f"+212{d1}{a}{b}{c}{d}"


def make_cv(idx: int, rng: random.Random) -> dict:
    lang = rng.choices(["fr", "en"], weights=[0.65, 0.35])[0]
    first, last = rng.choice(MA_FIRST), rng.choice(MA_LAST)
    prof = PROFILES[rng.choice(list(PROFILES))]
    city, country = rng.choice(CITIES)
    skills = rng.sample(prof["skills"], k=rng.randint(6, min(10, len(prof["skills"]))))
    date_style = rng.choice(["slash", "month", "iso"])
    incomplete = rng.random() < 0.15

    # expériences, de la plus récente à la plus ancienne
    experiences, y, m = [], 2026, 9
    n_exp = rng.randint(1, 4)
    companies = rng.sample(COMPANIES, n_exp)  # entreprises distinctes (ordre de lecture mesurable)
    for k in range(n_exp):
        dur_m = rng.randint(10, 36)
        end_total = y * 12 + (m - 1)
        start_total = end_total - dur_m
        sy, sm = divmod(start_total, 12)
        s1, s2 = rng.sample(skills, 2)
        bullets = [b.format(s1=s1, s2=s2, n=rng.randint(10, 60)) for b in rng.sample(BULLETS[lang], k=rng.randint(2, 4))]
        end_label = LABELS[lang]["present"] if not experiences else fmt_date(y, m, date_style, lang)
        experiences.append(dict(
            title=rng.choice(prof["titles"]), company=companies[k],
            start=fmt_date(sy, sm + 1, date_style, lang), end=end_label, bullets=bullets))
        y, m = sy, sm + 1  # l'expérience précédente finit quand celle-ci commence
        if m == 0:
            y, m = y - 1, 12

    last_exp_start = experiences[-1]["start"]
    edu_end = rng.randint(2012, 2024)
    education = [dict(degree=rng.choice(DEGREES[lang]), institution=rng.choice(INSTITUTIONS),
                      start_year=str(edu_end - rng.choice([2, 3, 5])), end_year=str(edu_end))]
    if rng.random() < 0.5:
        education.append(dict(degree="Baccalauréat Sciences" if lang == "fr" else "High School Diploma",
                              institution="Lycée Lyautey" if lang == "fr" else "International School",
                              start_year=str(edu_end - 8), end_year=str(edu_end - 6)))

    title = experiences[0]["title"]
    cv = dict(
        id=f"cv_{idx:03d}", lang=lang, labels=LABELS[lang], date_style=date_style,
        identity=dict(full_name=f"{first} {last}",
                      email=f"{ascii_lower(first)}.{ascii_lower(last)}@{rng.choice(['gmail.com', 'outlook.com', 'yahoo.fr'])}",
                      phone=make_phone(rng), city=city, country=country),
        summary=("" if incomplete else
                 (f"{title} avec {rng.randint(1, 8)} ans d'expérience, spécialisé en {skills[0]}, {skills[1]} et {skills[2]}."
                  if lang == "fr" else
                  f"{title} with {rng.randint(1, 8)} years of experience, specialised in {skills[0]}, {skills[1]} and {skills[2]}.")),
        experiences=experiences, education=education, skills=skills,
        languages=[] if incomplete else [
            dict(name="Français" if lang == "fr" else "French", level=rng.choice(LANG_LEVELS[2:])),
            dict(name="Anglais" if lang == "fr" else "English", level=rng.choice(LANG_LEVELS[:4]))],
        certifications=[] if incomplete or rng.random() < 0.4 else rng.sample(CERTS, k=rng.randint(1, 2)),
        incomplete=incomplete,
    )
    return cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    for i in range(1, args.n + 1):
        cv = make_cv(i, rng)
        (JSON_DIR / f"{cv['id']}.json").write_text(json.dumps(cv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.n} CV écrits dans {JSON_DIR}")


if __name__ == "__main__":
    main()
