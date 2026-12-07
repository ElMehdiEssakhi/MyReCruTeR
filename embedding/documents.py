"""Step 1: turn a parsed CV (dict) into one text per section."""
import json
import re
import unicodedata


def make_documents(cv):
    """Return one text per section. Identity is left out on purpose."""
    docs = {}

    # experiences: title, company, bullets
    parts = []
    for exp in cv["experiences"]:
        parts.append(exp["title"] + " " + exp["company"])
        for bullet in exp["bullets"]:
            parts.append(bullet)
    docs["experience"] = " ".join(parts)

    # skills: one joined text
    docs["skills"] = " ".join(cv["skills"])

    # education: degree + institution
    parts = []
    for edu in cv["education"]:
        parts.append(edu["degree"] + " " + edu["institution"])
    docs["education"] = " ".join(parts)

    docs["summary"] = cv["summary"]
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