"""Markdown tables for the benchmark.

The score fields come straight from :func:`syntax.evaluate.evaluate`, so the
numbers are comparable with ``syntax.bench`` and the notebook. Latency and
token throughput are averaged the same way as the scores.
"""
from __future__ import annotations

from syntax.evaluate import aggregate

COLUMNS = (
    ("overall", "global"),
    ("identity.accuracy", "identité"),
    ("summary_f1", "résumé"),
    ("experiences.f1", "exp. F1"),
    ("experiences.start", "début"),
    ("experiences.end", "fin"),
    ("experiences.bullets_f1", "puces"),
    ("education.f1", "formation"),
    ("skills_f1", "compét."),
    ("languages.f1", "langues"),
    ("certifications_f1", "certifs"),
)

OPS = (
    ("json_ok", "JSON ok"),
    ("repaired", "réparé"),
    ("truncated", "tronqué"),
)


def _f(value: float) -> str:
    return f"{value:.3f}"


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summary_table(rows: list[dict], *, order: list[str] | None = None) -> str:
    """One row per model, averaged over the CVs."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model"], []).append(row)
    names = order or list(groups)

    head = (
        "| modèle | n | "
        + " | ".join(label for _, label in COLUMNS)
        + " | "
        + " | ".join(label for _, label in OPS)
        + " | latence s | tok/s |"
    )
    sep = "|" + "---|" * (3 + len(COLUMNS) + len(OPS) + 2)
    lines = [head, sep]

    for name in names:
        model_rows = groups.get(name)
        if not model_rows:
            continue
        scores = aggregate([r["scores"] for r in model_rows])
        cells = " | ".join(_f(scores.get(key, 0.0)) for key, _ in COLUMNS)
        ops = " | ".join(_f(_mean(float(r[key]) for r in model_rows)) for key, _ in OPS)
        latency = _mean(r["latency_ms"] for r in model_rows) / 1000
        throughput = _mean(r["tokens_per_sec"] for r in model_rows)
        lines.append(
            f"| {name} | {len(model_rows)} | {cells} | {ops} | "
            f"{latency:.1f} | {throughput:.1f} |"
        )
    return "\n".join(lines)


def per_cv_table(rows: list[dict], cvs: list[str], models: list[str]) -> str:
    """Overall score per (model, CV). Also shows where a run failed."""
    by_key = {(r["model"], r["cv"]): r for r in rows}
    head = "| cv | " + " | ".join(models) + " |"
    sep = "|" + "---|" * (len(models) + 1)
    lines = [head, sep]
    for cv in cvs:
        cells = []
        for model in models:
            row = by_key.get((model, cv))
            if row is None:
                cells.append("—")
            elif not row["json_ok"]:
                cells.append("erreur")
            else:
                cells.append(_f(row["scores"]["overall"]))
        lines.append(f"| {cv} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def failures(rows: list[dict]) -> str:
    """List invalid/truncated/error runs, if any, so they are not hidden."""
    bad = [r for r in rows if not r["json_ok"] or r.get("error")]
    if not bad:
        return "Aucun échec JSON."
    lines = ["| modèle | cv | json_ok | tronqué | erreur |", "|---|---|---|---|---|"]
    for row in bad:
        lines.append(
            f"| {row['model']} | {row['cv']} | {row['json_ok']} | "
            f"{row['truncated']} | {str(row.get('error') or '')[:120]} |"
        )
    return "\n".join(lines)
