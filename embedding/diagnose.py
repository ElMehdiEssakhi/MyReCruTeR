"""Step 3: why does an offer miss its relevant CVs?

    python -m embedding.diagnose offer_06
    python -m embedding.diagnose offer_02 --alpha 0.7

For the chosen offer it prints the top 5, then every relevant CV that is NOT in
the top 5, with its rank inside each section (experience / skills / education).
A rank of 1 means best of the 30 CVs for that section. 'none' = no signal at all.
"""
import argparse

from embedding.bm25 import build_index
from embedding.dense import build_dense_index, build_experience_index
from embedding.evaluate import WEIGHTS, rank_all
from embedding.hybrid import hybrid_search, offer_queries
from embedding.loaders import load_cvs, load_labels, load_offers


def section_ranks(offer, bm25_index, dense_index, exp_index, alpha):
    queries = offer_queries(offer)
    n = len(bm25_index["ids"])
    ranks = {}
    for section in WEIGHTS:
        results = hybrid_search(
            bm25_index, dense_index, exp_index, queries[section], section,
            alpha=alpha, top_k=n, fusion="rrf",
        )
        ranks[section] = {
            cid: (i + 1 if score > 0 else None)
            for i, (cid, score) in enumerate(results)
        }
    return ranks


def describe(cv):
    title = cv["experiences"][0]["title"] if cv["experiences"] else "-"
    return f"{title} | skills: {', '.join(cv['skills'][:6])}"


def fmt(rank):
    return "none" if rank is None else str(rank)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("offer_id")
    parser.add_argument("--alpha", type=float, default=0.7)
    args = parser.parse_args()

    cvs = {cv["id"]: cv for cv in load_cvs()}
    offers = {o["id"]: o for o in load_offers()}
    relevant = set(load_labels()[args.offer_id])
    offer = offers[args.offer_id]

    bm25_index = build_index(list(cvs.values()))
    dense_index = build_dense_index(list(cvs.values()))
    exp_index = build_experience_index(list(cvs.values()))

    ranked = rank_all([offer], bm25_index, dense_index, exp_index, args.alpha, "rrf")[args.offer_id]
    ranks = section_ranks(offer, bm25_index, dense_index, exp_index, args.alpha)

    print(f"\n{offer['title']}  (alpha={args.alpha})")
    print("required:", offer["required_skills"], "| preferred:", offer["preferred_skills"])

    def show(cid, overall):
        mark = "HIT " if cid in relevant else "MISS"
        r = ", ".join(f"{s[:3]}={fmt(ranks[s][cid])}" for s in WEIGHTS)
        print(f"  {mark} #{overall:<3}{cid}  [{r}]  {describe(cvs[cid])}")

    print("\nTOP 5:")
    for i, cid in enumerate(ranked[:5], start=1):
        show(cid, i)

    print("\nRELEVANT BUT NOT IN TOP 5:")
    for cid in sorted(relevant):
        if cid not in ranked[:5]:
            show(cid, ranked.index(cid) + 1)


if __name__ == "__main__":
    main()