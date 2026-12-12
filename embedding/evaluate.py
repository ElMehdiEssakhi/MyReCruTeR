"""Step 2: reproducible baseline evaluation for the embedding/ search.

Run from the repository root (the loaders use paths relative to it):

    python -m embedding.evaluate
    python -m embedding.evaluate --alpha 0.5 0.7 1.0
    python -m embedding.evaluate --out embedding/results/baseline.json

It mirrors the notebook (same weights, same labels, same search_offer call) but
reports more than P@5, and shows which relevant CVs were missed and at what rank.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from embedding.bm25 import build_index
from embedding.dense import MODEL_NAME, build_dense_index, build_experience_index
from embedding.hybrid import search_offer
from embedding.loaders import load_cvs, load_labels, load_offers

# Same section weights as the notebook.
WEIGHTS = {"experience": 0.5, "skills": 0.4, "education": 0.1}

K_PRECISION = 5
K_RECALL = 10
K_NDCG = 10


# --------------------------------------------------
# Metrics (pure functions, binary relevance)
# --------------------------------------------------

def precision_at_k(ranked, relevant, k):
    return sum(1 for c in ranked[:k] if c in relevant) / k


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for c in ranked[:k] if c in relevant) / len(relevant)


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, c in enumerate(ranked[:k])
        if c in relevant
    )
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def precision_ceiling(relevant, k):
    """Best possible P@k: an offer with 4 relevant CVs can never exceed 0.8 at k=5."""
    return min(len(relevant), k) / k


# --------------------------------------------------
# Ranking + evaluation
# --------------------------------------------------

def rank_all(offers, bm25_index, dense_index, exp_index, alpha, fusion):
    """Full ranking (all CVs) per offer: {offer_id: [candidate_id, ...]}."""
    ranked = {}
    for offer in offers:
        results = search_offer(
            bm25_index, dense_index, exp_index, offer,
            weights=WEIGHTS, alpha=alpha, top_k=10**6, fusion=fusion,
        )
        ranked[offer["id"]] = [cid for cid, _score, _details in results]
    return ranked


def evaluate(ranked_by_offer, labels):
    rows = []
    for offer_id, ranked in ranked_by_offer.items():
        relevant = set(labels.get(offer_id, []))
        missed = [
            (cid, ranked.index(cid) + 1)
            for cid in sorted(relevant)
            if cid in ranked and cid not in ranked[:K_PRECISION]
        ]
        rows.append({
            "offer_id": offer_id,
            "n_relevant": len(relevant),
            f"P@{K_PRECISION}": precision_at_k(ranked, relevant, K_PRECISION),
            f"P@{K_PRECISION}_ceiling": precision_ceiling(relevant, K_PRECISION),
            f"R@{K_RECALL}": recall_at_k(ranked, relevant, K_RECALL),
            f"nDCG@{K_NDCG}": ndcg_at_k(ranked, relevant, K_NDCG),
            "relevant_outside_top5": missed,
        })

    def mean(key):
        return sum(r[key] for r in rows) / len(rows) if rows else 0.0

    keys = [
        f"P@{K_PRECISION}", f"P@{K_PRECISION}_ceiling",
        f"R@{K_RECALL}", f"nDCG@{K_NDCG}",
    ]
    return rows, {k: mean(k) for k in keys}


# --------------------------------------------------
# Output
# --------------------------------------------------

def print_report(title_by_id, rows, means, alpha, fusion):
    p, pc = f"P@{K_PRECISION}", f"P@{K_PRECISION}_ceiling"
    r, n = f"R@{K_RECALL}", f"nDCG@{K_NDCG}"

    print(f"\n=== fusion={fusion}  alpha={alpha}  weights={WEIGHTS} ===")
    print(f"{'offer':<10}{'title':<30}{'#rel':>5}{p:>8}{'max':>6}{r:>8}{n:>9}")
    for row in rows:
        title = title_by_id.get(row["offer_id"], "")[:28]
        print(
            f"{row['offer_id']:<10}{title:<30}{row['n_relevant']:>5}"
            f"{row[p]:>8.2f}{row[pc]:>6.2f}{row[r]:>8.2f}{row[n]:>9.2f}"
        )
    print(
        f"{'MEAN':<10}{'':<30}{'':>5}"
        f"{means[p]:>8.3f}{means[pc]:>6.3f}{means[r]:>8.3f}{means[n]:>9.3f}"
    )

    print("\nRelevant CVs NOT in the top 5 (candidate, rank):")
    for row in rows:
        if row["relevant_outside_top5"]:
            items = ", ".join(f"{c}@{rk}" for c, rk in row["relevant_outside_top5"])
            print(f"  {row['offer_id']}: {items}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.7],
                        help="dense weight(s): 0 = BM25 only, 1 = dense only")
    parser.add_argument("--fusion", default="rrf")
    parser.add_argument("--out", default=None, help="write results as JSON")
    args = parser.parse_args()

    cvs = load_cvs()
    offers = load_offers()
    labels = load_labels()

    cv_ids = {cv["id"] for cv in cvs}
    bad = {o: [c for c in ids if c not in cv_ids] for o, ids in labels.items()}
    bad = {o: ids for o, ids in bad.items() if ids}
    if bad:
        print("WARNING: labels reference unknown CV ids:", bad)

    print(f"CVs: {len(cvs)} | offers: {len(offers)} | model: {MODEL_NAME}")

    bm25_index = build_index(cvs)
    dense_index = build_dense_index(cvs)
    exp_index = build_experience_index(cvs)

    title_by_id = {o["id"]: o["title"] for o in offers}
    all_results = []

    for alpha in args.alpha:
        ranked = rank_all(offers, bm25_index, dense_index, exp_index, alpha, args.fusion)
        rows, means = evaluate(ranked, labels)
        print_report(title_by_id, rows, means, alpha, args.fusion)
        all_results.append({"alpha": alpha, "means": means, "per_offer": rows})

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "model": MODEL_NAME,
            "fusion": args.fusion,
            "weights": WEIGHTS,
            "n_cvs": len(cvs),
            "n_offers": len(offers),
            "results": all_results,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()