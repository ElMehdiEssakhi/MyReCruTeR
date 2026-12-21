"""python -m field_classifier.cli prepare|evaluate|train|predict|synthetic"""
from __future__ import annotations

import argparse
import json

from .storage import (data_dir, is_synthetic, outside_repo,
                      require_authorization)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="field_classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("source", help="dossier des CV")
    sub.add_parser("evaluate")
    sub.add_parser("train")
    sub.add_parser("synthetic", help="données fictives (tests)")
    p = sub.add_parser("predict")
    p.add_argument("file")
    p.add_argument("--method", choices=["model", "baseline"], default="model")
    args = parser.parse_args(argv)

    if args.command == "predict":
        from .predict import classify_file
        print(json.dumps(classify_file(args.file, method=args.method),
                         ensure_ascii=False))
        return
    data = data_dir()
    if args.command == "synthetic":
        from .synthetic import generate
        generate(data)
        return
    require_authorization(data)
    if args.command == "prepare":
        if is_synthetic(data):
            raise SystemExit("Utilisez un dossier distinct pour les vrais CV.")
        from .data import prepare
        prepare(outside_repo(args.source), data)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        evaluate(data)
    else:
        import joblib

        from .data import load_dataset, merge_rare
        from .evaluate import FOLDS
        from .model import build_model
        rows, merged, _ = merge_rare(load_dataset(data), FOLDS)
        model = build_model().fit([r["text"] for r in rows],
                                  [r["label"] for r in rows])
        (data / "model").mkdir(exist_ok=True)
        joblib.dump(model, data / "model" / "model.joblib")
        print(f"Modèle entraîné sur {len(rows)} CV (fusions : {merged}).")


if __name__ == "__main__":
    main()
