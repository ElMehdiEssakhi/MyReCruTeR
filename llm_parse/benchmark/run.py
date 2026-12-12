"""Benchmark CLI: several local Ollama models, same text, same evaluator.

    python -m llm_parse.benchmark                 # default 3 models x 5 CVs
    python -m llm_parse.benchmark --limit 1       # smoke test on cv_001
    python -m llm_parse.benchmark --models gemma3:1b qwen3.5:4b
    python -m llm_parse.benchmark --json-schema   # schema-constrained decoding
    python -m llm_parse.benchmark --refresh-text  # re-run OCR, ignore cache

Inputs are the real CV images, OCR'd once and cached. The reference is
``cv_benchmark/real_cvs_gold_jsons`` (machine-generated, so treat absolute
scores as approximate; the bias is identical for every model).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from syntax import parse as parse_rules
from syntax.evaluate import evaluate

from . import report
from .config import (
    DEFAULT_CVS,
    DEFAULT_MODELS,
    RESULT_DIR,
    ModelSpec,
    gold_for,
    image_for,
)
from .models import parse_with
from .texts import load_text


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _spec(name: str, *, thinking: bool) -> ModelSpec:
    for spec in DEFAULT_MODELS:
        if spec.name == name:
            return spec if not thinking else ModelSpec(**{**spec.__dict__, "think": None})
    return ModelSpec(name, think=None if thinking else False)


def _row(result, spec: ModelSpec, cv_id: str, scores: dict) -> dict:
    usage = result.usage or {}
    eval_count = usage.get("eval_count") or 0
    seconds = result.latency_ms / 1000 if result.latency_ms else 0.0
    return {
        "model": spec.name,
        "cv": cv_id,
        "json_ok": bool(result.json_ok),
        "repaired": bool(result.repaired),
        "truncated": bool(result.truncated),
        "latency_ms": float(result.latency_ms),
        "prompt_eval_count": usage.get("prompt_eval_count"),
        "eval_count": usage.get("eval_count"),
        "tokens_per_sec": (eval_count / seconds) if seconds and eval_count else 0.0,
        "format_used": result.format_used,
        "error": result.error,
        "issues": list(result.issues),
        "scores": scores,
    }


def _empty_scores(gold: dict) -> dict:
    from syntax.schema import empty

    return evaluate(gold, empty())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare local Ollama models on CV text -> JSON")
    ap.add_argument("--models", nargs="+", help="Ollama model names (default: config)")
    ap.add_argument("--cvs", nargs="+", help="cv ids such as cv_001 (default: 5 CVs)")
    ap.add_argument("--limit", type=int, default=0, help="keep the first N CVs")
    ap.add_argument("--json-schema", action="store_true",
                    help="send CV_JSON_SCHEMA as Ollama format (constrained decoding)")
    ap.add_argument("--thinking", action="store_true",
                    help="use Ollama's default thinking mode instead of forcing it off")
    ap.add_argument("--refresh-text", action="store_true", help="re-run OCR, ignore cache")
    ap.add_argument("--no-rules", action="store_true", help="skip the rule-based baseline")
    ap.add_argument("--out", help="output directory (default: results/<timestamp>)")
    args = ap.parse_args(argv)

    models = [_spec(name, thinking=args.thinking)
              for name in (args.models or [s.name for s in DEFAULT_MODELS])]
    cvs = list(args.cvs or DEFAULT_CVS)
    if args.limit:
        cvs = cvs[: args.limit]
    if not cvs:
        print("aucun CV à évaluer", file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else RESULT_DIR / datetime.now().strftime("bench_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    # --- inputs: cache text once, all models see the same string -------------
    texts: dict[str, str] = {}
    inputs: dict[str, dict] = {}
    for cv_id in cvs:
        gold_path = gold_for(cv_id)
        if gold_path is None:
            print(f"[skip] {cv_id}: no gold JSON", file=sys.stderr)
            continue
        text, source = load_text(cv_id, refresh=args.refresh_text)
        texts[cv_id] = text
        inputs[cv_id] = {
            "chars": len(text),
            "source": source,
            "image": str(image_for(cv_id) or ""),
            "gold": str(gold_path),
        }
        print(f"[input] {cv_id}: {len(text)} chars ({source})", flush=True)

    cvs = [cv for cv in cvs if cv in texts]
    if not cvs:
        print("aucun CV exploitable", file=sys.stderr)
        return 1

    rows: list[dict] = []
    total = len(cvs) * len(models)
    done = 0
    for cv_id in cvs:
        text = texts[cv_id]
        gold = json.loads(gold_for(cv_id).read_text(encoding="utf-8"))
        for spec in models:
            done += 1
            print(f"[{done}/{total}] {spec.name} x {cv_id} ...", end=" ", flush=True)
            try:
                result = parse_with(spec, text, json_schema=args.json_schema)
                scores = evaluate(gold, result.data)
            except Exception as exc:  # noqa: BLE001 - a benchmark must not abort
                print(f"ERREUR {type(exc).__name__}: {exc}", flush=True)
                rows.append({
                    "model": spec.name, "cv": cv_id, "json_ok": False,
                    "repaired": False, "truncated": False, "latency_ms": 0.0,
                    "prompt_eval_count": None, "eval_count": None,
                    "tokens_per_sec": 0.0, "format_used": "",
                    "error": f"{type(exc).__name__}: {exc}", "issues": [],
                    "scores": _empty_scores(gold),
                })
                continue

            row = _row(result, spec, cv_id, scores)
            rows.append(row)

            raw_dir = out / "raw" / _slug(spec.name)
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{cv_id}.txt").write_text(result.raw or "", encoding="utf-8")
            pred_dir = out / "pred" / _slug(spec.name)
            pred_dir.mkdir(parents=True, exist_ok=True)
            (pred_dir / f"{cv_id}.json").write_text(
                json.dumps(result.data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"json_ok={result.json_ok} overall={scores['overall']:.3f} "
                f"{result.latency_ms:.0f}ms",
                flush=True,
            )

    # --- rule-based baseline on the same cached text -------------------------
    if not args.no_rules:
        for cv_id in cvs:
            gold = json.loads(gold_for(cv_id).read_text(encoding="utf-8"))
            started = time.perf_counter()
            pred = parse_rules(texts[cv_id])
            seconds = time.perf_counter() - started
            rows.append({
                "model": "rules", "cv": cv_id, "json_ok": True,
                "repaired": False, "truncated": False,
                "latency_ms": seconds * 1000, "prompt_eval_count": None,
                "eval_count": None, "tokens_per_sec": 0.0, "format_used": "",
                "error": None, "issues": [], "scores": evaluate(gold, pred),
            })

    # --- write details + report ---------------------------------------------
    (out / "details.json").write_text(
        json.dumps({"inputs": inputs, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model_names = [spec.name for spec in models]
    report_order = model_names + ([] if args.no_rules else ["rules"])
    table = report.summary_table(rows, order=report_order)
    per_cv = report.per_cv_table(rows, cvs, report_order)
    fails = report.failures([r for r in rows if r["model"] != "rules"])

    md = [
        "# Benchmark LLM local — texte -> JSON",
        "",
        f"- modèles : {', '.join(model_names)}",
        f"- CV : {', '.join(cvs)}",
        f"- décodage : {'json_schema' if args.json_schema else 'format=json'}",
        f"- thinking : {'défaut du modèle' if args.thinking else 'désactivé'}",
        "",
        "## Moyennes par modèle",
        "",
        table,
        "",
        "## Score global par CV",
        "",
        per_cv,
        "",
        "## Échecs JSON",
        "",
        fails,
        "",
    ]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + table)
    print("\n" + per_cv)
    if fails != "Aucun échec JSON.":
        print("\n" + fails)
    print(f"\nrésultats : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
