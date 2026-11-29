"""Étape 2 : JSON + templates Jinja2 -> PDF natifs (WeasyPrint).

Nom des fichiers : <id>__<template>__native.pdf
Usage : python 02_generate_pdfs.py [--templates one_column sidebar table]
"""
import argparse
import json

from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

from common import JSON_DIR, PDF_DIR, TEMPLATES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", nargs="*", help="noms sans .html (défaut : tous)")
    args = ap.parse_args()
    names = args.templates or sorted(p.stem for p in TEMPLATES.glob("*.html"))
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=True)
    count = 0
    for jp in sorted(JSON_DIR.glob("cv_*.json")):
        cv = json.loads(jp.read_text(encoding="utf-8"))
        for name in names:
            html = env.get_template(f"{name}.html").render(cv=cv)
            HTML(string=html).write_pdf(str(PDF_DIR / f"{cv['id']}__{name}__native.pdf"))
            count += 1
    print(f"{count} PDF natifs générés dans {PDF_DIR}")


if __name__ == "__main__":
    main()
