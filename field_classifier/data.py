"""Préparation des CV (extraction, anonymisation, déduplication) et chargement."""
from __future__ import annotations

import csv
import hashlib
import hmac
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from syntax import parse_document

from .anonymize import EMAIL, anonymize, phones
from .classes import CLASSES, OTHER
from .textutil import fold, language

FIELDS = ["id", "label", "lang", "pii_reviewed", "note"]
SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        delimiter = ";" if ";" in fh.readline() else ","
        fh.seek(0)
        return list(csv.DictReader(fh, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def _shingles(text: str) -> set[tuple]:
    words = re.findall(r"\w+", fold(text))
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def group_candidates(docs: list[dict]) -> list[list[dict]]:
    """Regroupe les documents d'une même personne (email, téléphone ou texte)."""
    parent = list(range(len(docs)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(docs):
        for j in range(i):
            b = docs[j]
            union = a["shingles"] | b["shingles"]
            if a["keys"] & b["keys"] or (
                    union and len(a["shingles"] & b["shingles"]) / len(union) >= 0.8):
                parent[root(i)] = root(j)
    groups: dict[int, list[dict]] = {}
    for i, doc in enumerate(docs):
        groups.setdefault(root(i), []).append(doc)
    return list(groups.values())


def prepare(source: Path, data: Path) -> None:
    from cv_pipeline import run  # extraction existante, inchangée

    private, texts = data / "private", data / "texts"
    private.mkdir(exist_ok=True, mode=0o700)
    texts.mkdir(exist_ok=True, mode=0o700)
    key_path = private / "key"
    if not key_path.exists():
        key_path.write_bytes(os.urandom(32))
    key = key_path.read_bytes()

    docs, failed = [], []
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in SUFFIXES:
            continue
        result = run(path)
        if result.error or not result.text.strip():
            failed.append({"file": str(path), "error": result.error or "vide"})
            continue
        identity = parse_document(result.text).data["identity"]
        keys = {e.lower() for e in EMAIL.findall(result.text)[:1]}
        keys |= set(phones(result.text)[:1])
        clean = anonymize(result.text)
        docs.append({"path": path, "text": clean, "keys": keys,
                     "name": fold(identity["full_name"]).strip(),
                     "shingles": _shingles(clean)})

    old = {r["id"]: r for r in read_csv(data / "labels.csv")}
    rows, mapping, ids = [], [], set()
    groups = group_candidates(docs)
    names = Counter(g[0]["name"] for g in groups if g[0]["name"])
    for group in groups:
        latest = max(group, key=lambda d: d["path"].stat().st_mtime)
        all_keys = sorted(set().union(*(d["keys"] for d in group)))
        seed = all_keys[0] if all_keys else latest["text"]
        cid = hmac.new(key, seed.encode(), hashlib.sha256).hexdigest()[:12]
        ids.add(cid)
        target = texts / f"{cid}.txt"
        previous = old.get(cid, {})
        unchanged = (target.exists()
                     and target.read_text(encoding="utf-8") == latest["text"])
        if not unchanged:
            target.write_text(latest["text"], encoding="utf-8")
        row = {f: previous.get(f, "") for f in FIELDS}
        row.update(id=cid, lang=previous.get("lang") or language(latest["text"]))
        if not unchanged:
            row["pii_reviewed"] = ""
        if names[latest["name"]] > 1:
            row["note"] = "homonyme : vérifier doublon (voir private/mapping.csv)"
        rows.append(row)
        mapping += [{"id": cid, "file": str(d["path"])} for d in group]

    if (data / "labels.csv").exists():
        shutil.copy(data / "labels.csv", data / "labels.backup.csv")
    for stale in texts.glob("*.txt"):
        if stale.stem not in ids:
            stale.unlink()
    write_csv(data / "labels.csv", rows, FIELDS)
    write_csv(private / "mapping.csv", mapping, ["id", "file"])
    write_csv(private / "failed.csv", failed, ["file", "error"])
    print(f"{len(docs)} documents lus, {len(rows)} candidats uniques, "
          f"{len(failed)} échecs. Étiquetez : {data / 'labels.csv'}")


def load_dataset(data: Path) -> list[dict]:
    rows = [r for r in read_csv(data / "labels.csv") if r["label"].strip()]
    if not rows:
        raise SystemExit("Aucune ligne étiquetée dans labels.csv.")
    seen: set[str] = set()
    for row in rows:
        row["label"] = row["label"].strip().lower()
        if row["label"] not in CLASSES:
            raise SystemExit(f"{row['id']} : label inconnu {row['label']!r}.")
        if row["pii_reviewed"].strip().lower() not in {"yes", "oui"}:
            raise SystemExit(f"{row['id']} : relisez le texte puis mettez "
                             "pii_reviewed=oui.")
        if row["id"] in seen:
            raise SystemExit(f"{row['id']} : candidat en double.")
        seen.add(row["id"])
        row["text"] = (data / "texts" / f"{row['id']}.txt").read_text(
            encoding="utf-8")
    return sorted(rows, key=lambda r: r["id"])


def merge_rare(rows: list[dict], minimum: int) -> tuple[list[dict], dict, list]:
    """Fusionne les classes trop petites dans 'other', sinon les met de côté."""
    counts = Counter(r["label"] for r in rows)
    merged = {c: n for c, n in counts.items() if c != OTHER and n < minimum}
    out = [dict(r, label=OTHER if r["label"] in merged else r["label"])
           for r in rows]
    set_aside: list[dict] = []
    if 0 < sum(r["label"] == OTHER for r in out) < minimum:
        set_aside = [r for r in out if r["label"] == OTHER]
        out = [r for r in out if r["label"] != OTHER]
    if len({r["label"] for r in out}) < 2:
        raise SystemExit("Moins de 2 classes exploitables : étiquetez plus de CV.")
    return out, merged, set_aside
