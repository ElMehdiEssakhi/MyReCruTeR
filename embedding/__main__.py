"""Small CLI for the embedding prototype.

Run from the repo root:
    python -m embedding search --offer offer_01
    python -m embedding eval --alpha 0.7
    python -m embedding diagnose offer_01
"""

from __future__ import annotations

import argparse
import json


def _build_indexes():
    from embedding.bm25 import build_index
    from embedding.dense import build_dense_index, build_experience_index
    from embedding.loaders import load_cvs

    cvs = load_cvs()
    return cvs, build_index(cvs), build_dense_index(cvs), build_experience_index(cvs)


def cmd_search(args):
    from embedding.hybrid import search_offer
    from embedding.loaders import load_offers

    offers = {o["id"]: o for o in load_offers()}
    if args.offer not in offers:
        raise SystemExit(f"Unknown offer: {args.offer}. Available: {', '.join(sorted(offers))}")

    _cvs, bm25_index, dense_index, exp_index = _build_indexes()
    weights = {"experience": 0.5, "skills": 0.4, "education": 0.1}
    results = search_offer(
        bm25_index,
        dense_index,
        exp_index,
        offers[args.offer],
        weights=weights,
        alpha=args.alpha,
        top_k=args.top_k,
        fusion="rrf",
    )
    payload = [
        {"candidate_id": cid, "score": round(score, 6), "sections": details}
        for cid, score, details in results
    ]
    print(json.dumps({"offer": args.offer, "alpha": args.alpha, "weights": weights, "results": payload}, indent=2, ensure_ascii=False))


def cmd_eval(args):
    from embedding.evaluate import main as eval_main
    import sys

    argv = ["embedding.evaluate", "--alpha", *[str(a) for a in args.alpha]]
    if args.out:
        argv += ["--out", args.out]
    sys.argv = argv
    eval_main()


def cmd_diagnose(args):
    from embedding.diagnose import main as diagnose_main
    import sys

    sys.argv = ["embedding.diagnose", args.offer_id, "--alpha", str(args.alpha)]
    diagnose_main()


def main():
    parser = argparse.ArgumentParser(prog="python -m embedding", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Rank CVs for a stored offer")
    p_search.add_argument("--offer", required=True, help="Offer id (e.g. offer_01)")
    p_search.add_argument("--alpha", type=float, default=0.7)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_eval = sub.add_parser("eval", help="Run evaluation against labels")
    p_eval.add_argument("--alpha", type=float, nargs="+", default=[0.7])
    p_eval.add_argument("--out", default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_diag = sub.add_parser("diagnose", help="Diagnose one offer")
    p_diag.add_argument("offer_id")
    p_diag.add_argument("--alpha", type=float, default=0.7)
    p_diag.set_defaults(func=cmd_diagnose)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
