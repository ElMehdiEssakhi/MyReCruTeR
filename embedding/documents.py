"""Step 1: turn a parsed CV (dict) into one text per section."""
import json
import re
import unicodedata


def make_documents(cv):
    """Return one text per section. Identity is left out on purpose."""
    docs = {}

    # experiences: title, company, bullets
    parts = []
    for exp in cv.get("experiences", []):
        parts.append((exp.get("title", "") + " " + exp.get("company", "")).strip())
        for bullet in exp.get("bullets", []):
            parts.append(bullet)
    docs["experience"] = " ".join(p for p in parts if p)

    # projects: name, description, role, technologies, bullets
    parts = []
    for proj in cv.get("projects", []):
        parts.append((proj.get("name", "") + " " + proj.get("role", "")).strip())
        if proj.get("description"):
            parts.append(proj["description"])
        for tech in proj.get("technologies", []):
            parts.append(tech)
        for bullet in proj.get("bullets", []):
            parts.append(bullet)
    docs["projects"] = " ".join(p for p in parts if p)

    # skills: one joined text
    docs["skills"] = " ".join(cv.get("skills", []))

    # education: degree + institution
    parts = []
    for edu in cv.get("education", []):
        parts.append((edu.get("degree", "") + " " + edu.get("institution", "")).strip())
    docs["education"] = " ".join(p for p in parts if p)
    return docs


def tokenize(text):
    """Lowercase, remove accents, keep tokens like node.js, c++, c#."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    tokens = re.findall(r"[a-z0-9+#.]+", text)
    clean = []
    for token in tokens:
        token = token.strip(".")
        if token:
            clean.append(token)
    return clean