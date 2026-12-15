"""Offline A/B: matching-1.1 vs matching-2.0 on labelled offer/candidate pairs.

Run from the repository root::

    python -m embedding.eval                      # graded pairs.json, 2 held-out offers
    python -m embedding.eval --holdout 3 --json embedding/results/matching_ab.json
    python -m embedding.eval --allow-binary --labels embedding/data/labels.json

**Input.** ``embedding/data/pairs.json`` holds graded human judgements::

    {
      "pairs": [
        {
          "offer_id": "offer_01",
          "cv_id": "cv_002",
          "grade": 2,                        # 0 = not a fit, 1 = maybe, 2 = shortlist
          "evidenced": ["description:0", "responsibility:1"]   # optional
        }
      ]
    }

``grade >= 2`` counts as relevant for P@5 and R@20; nDCG@10 uses graded gains
``2**grade - 1``. ``evidenced`` is the human answer to "which offer
requirements does this CV really evidence?" and is what **coverage precision**
needs: of the requirements matching-2.0 marks ``evidenced=True``, the fraction
a human also labelled as evidenced. When no pair carries ``evidenced``, that
metric is skipped (it is not approximated).

``embedding/data/labels.json`` (offer -> list of relevant CVs) only has binary
relevance. It is accepted with ``--allow-binary`` and a degraded grade of 2/0,
which makes nDCG collapse to the binary form; the report says so.

**What is scored.** The 1.1 baseline is the *skill component* of
``services.matching`` with the production weights (0.60 required / 0.15
preferred), renormalised over the parts the offer specifies. Languages,
experience and education are left out: the offline corpus has no normalised
profile tables for them, and they are identical for both sides of the A/B, so
only the ordering change caused by the semantic component is measured. These
numbers are therefore *not* comparable to API scores.

The 2.0 side adds ``services.semantic`` (imported from ``backend/``, the same
code the API runs) on evidence chunks rebuilt from the CV JSON with the same
unit rules as ``services.normalize`` (summary, experience block, one chunk per
bullet >= 5 words).

**Calibration is tuned, never fitted on the report.** ``lo``/``hi`` per kind
and the semantic weight are grid-searched on the tuning offers; the A/B is
printed for the held-out offers only, and is refused when fewer than two
offers remain. Nothing here may be presented as a measured improvement on
synthetic data: the labels must come from a human.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.services import semantic  # noqa: E402
from app.services.embeddings import Encoder  # noqa: E402

CV_DIR = ROOT / "cv_benchmark" / "data" / "json"
OFFER_DIR = ROOT / "embedding" / "data" / "offers"
PAIRS_PATH = ROOT / "embedding" / "data" / "pairs.json"
LABELS_PATH = ROOT / "embedding" / "data" / "labels.json"

RELEVANT_GRADE = 2
K_PRECISION = 5
K_RECALL = 20
K_NDCG = 10

# Grid searched on the tuning offers. The production defaults
# (semantic.SEMANTIC_CONFIG) are the "as shipped" row.
WEIGHT_GRID = (0.10, 0.15, 0.20, 0.25, 0.30)
LO_GRID = (0.25, 0.30, 0.35, 0.40, 0.45)
HI_OFFSETS = (0.20, 0.25, 0.30, 0.35)

MIN_BULLET_WORDS = 5
_CONTENT_WORD = re.compile(r"[\w+#.]{2,}", re.UNICODE)

REQUIRED_WEIGHT = 0.60
PREFERRED_WEIGHT = 0.15


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_cvs(folder: Path = CV_DIR, limit: int | None = None) -> list[dict[str, Any]]:
    paths = sorted(folder.glob("*.json"))
    if limit is not None:
        paths = paths[:limit]
    return [_read_json(path) for path in paths]


def load_offers(folder: Path = OFFER_DIR) -> list[dict[str, Any]]:
    return [_read_json(path) for path in sorted(folder.glob("*.json"))]


@dataclass(frozen=True)
class Pair:
    offer_id: str
    cv_id: str
    grade: int
    evidenced: frozenset[str]


def load_pairs(path: Path = PAIRS_PATH) -> list[Pair]:
    payload = _read_json(path)
    rows = payload["pairs"] if isinstance(payload, dict) else payload
    pairs = [
        Pair(
            offer_id=str(row["offer_id"]),
            cv_id=str(row["cv_id"]),
            grade=int(row.get("grade", 0)),
            evidenced=frozenset(map(str, row.get("evidenced") or [])),
        )
        for row in rows
    ]
    _validate_pairs(pairs)
    return pairs


def load_binary_labels(path: Path = LABELS_PATH) -> list[Pair]:
    """``{offer_id: [cv_id, ...]}`` as grade-2/0 pairs. Explicitly degraded."""
    labels = _read_json(path)
    pairs: list[Pair] = []
    for offer_id, cv_ids in labels.items():
        for cv_id in cv_ids:
            pairs.append(Pair(str(offer_id), str(cv_id), RELEVANT_GRADE, frozenset()))
    return pairs


def _validate_pairs(pairs: Sequence[Pair]) -> None:
    unknown = [pair.grade for pair in pairs if pair.grade not in (0, 1, 2)]
    if unknown:
        raise ValueError(f"grades must be 0, 1 or 2; got {sorted(set(unknown))}")


# ---------------------------------------------------------------------------
# Candidate evidence units (mirror of services.normalize, offline)
# ---------------------------------------------------------------------------


def word_count(text: str) -> int:
    return len(_CONTENT_WORD.findall(text))


def cv_evidence(cv: dict[str, Any]) -> list[tuple[str, str]]:
    """``(kind, text)`` for the chunks matching-2.0 scores against.

    Same rules as ``services.normalize``: the summary, one block per
    experience, and one chunk per bullet of at least ``MIN_BULLET_WORDS``
    words. Education and the skill bag are excluded there too: education is
    scored structurally and the skill bag is an exact-match signal.
    """
    units: list[tuple[str, str]] = []
    summary = " ".join(str(cv.get("summary") or "").split())
    if summary:
        units.append(("summary", summary))

    for experience in cv.get("experiences") or []:
        if not isinstance(experience, dict):
            continue
        bullets = [
            " ".join(str(bullet).split())
            for bullet in (experience.get("bullets") or [])
            if str(bullet).strip()
        ]
        heading = " - ".join(
            str(part).strip()
            for part in (experience.get("title"), experience.get("company"))
            if str(part or "").strip()
        )
        block = "\n".join([part for part in (heading, *bullets) if part])
        if block:
            units.append(("experience", block))
        for bullet in bullets:
            if word_count(bullet) >= MIN_BULLET_WORDS:
                units.append(("bullet", bullet))
    return units


def _fold_skill(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def skill_components(
    offer: dict[str, Any], cv: dict[str, Any]
) -> list[tuple[float, float]]:
    """The 1.1 skill component, the only part the offline corpus can score."""
    have = {_fold_skill(item) for item in (cv.get("skills") or [])}
    components: list[tuple[float, float]] = []
    for weight, key in (
        (REQUIRED_WEIGHT, "required_skills"),
        (PREFERRED_WEIGHT, "preferred_skills"),
    ):
        wanted = {_fold_skill(item) for item in (offer.get(key) or [])}
        wanted.discard("")
        if wanted:
            components.append((weight, len(wanted & have) / len(wanted)))
    return components


def combine(components: Sequence[tuple[float, float]]) -> float:
    total = sum(weight for weight, _value in components)
    if total <= 0:
        return 0.0
    return 100.0 * sum(weight * value for weight, value in components) / total


# ---------------------------------------------------------------------------
# Ranking and metrics
# ---------------------------------------------------------------------------


def ndcg_at_k(
    ranked: Sequence[str], grades: dict[str, int], k: int = K_NDCG
) -> float:
    dcg = 0.0
    for index, cv_id in enumerate(ranked[:k]):
        gain = float(2 ** grades.get(cv_id, 0) - 1)
        dcg += gain / math.log2(index + 2)
    # The ideal ranking uses every labelled CV, not only the retrieved ones.
    all_gains = sorted(
        (2 ** grade - 1 for grade in grades.values()), reverse=True
    )[:k]
    idcg = sum(
        float(gain) / math.log2(index + 2)
        for index, gain in enumerate(all_gains)
    )
    return dcg / idcg if idcg else 0.0


def precision_at_k(
    ranked: Sequence[str], grades: dict[str, int], k: int = K_PRECISION
) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for cv_id in ranked[:k] if grades.get(cv_id, 0) >= RELEVANT_GRADE)
    return hits / k


def recall_at_k(
    ranked: Sequence[str], grades: dict[str, int], k: int = K_RECALL
) -> float:
    relevant = {
        cv_id for cv_id, grade in grades.items() if grade >= RELEVANT_GRADE
    }
    if not relevant:
        return 0.0
    hits = sum(1 for cv_id in ranked[:k] if cv_id in relevant)
    return hits / len(relevant)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Rank correlation with average ranks for ties; ``None`` if undefined."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        position = 0
        while position < len(order):
            end = position
            while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
                end += 1
            average = (position + end) / 2.0 + 1.0
            for index in range(position, end + 1):
                result[order[index]] = average
            position = end + 1
        return result

    rank_x = ranks(xs)
    rank_y = ranks(ys)
    mean_x = sum(rank_x) / len(rank_x)
    mean_y = sum(rank_y) / len(rank_y)
    numerator = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(rank_x, rank_y)
    )
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in rank_x)
        * sum((y - mean_y) ** 2 for y in rank_y)
    )
    return numerator / denominator if denominator else None


def _mean(values: Iterable[float]) -> float:
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class OfferData:
    offer: dict[str, Any]
    requirements: list[semantic.Requirement]
    vectors: Any


def _encode_all(texts: Sequence[str], encoder: Any, batch_size: int) -> dict[str, list[float]]:
    unique = list(dict.fromkeys(text for text in texts if text))
    if not unique:
        return {}
    vectors = encoder.encode(
        unique, batch_size=batch_size, normalize_embeddings=True
    )
    return {text: [float(value) for value in vector] for text, vector in zip(unique, vectors)}


def prepare(
    offers: Sequence[dict[str, Any]],
    cvs: Sequence[dict[str, Any]],
    encoder: Any,
    batch_size: int,
) -> tuple[dict[str, OfferData], dict[str, list[tuple[str, list[float]]]]]:
    """Encode every requirement and every evidence unit exactly once."""
    requirements = {
        str(offer["id"]): semantic.offer_requirements(offer) for offer in offers
    }
    evidence = {str(cv["id"]): cv_evidence(cv) for cv in cvs}
    texts: list[str] = [item.text for items in requirements.values() for item in items]
    texts += [text for units in evidence.values() for _kind, text in units]
    lookup = _encode_all(texts, encoder, batch_size)

    offer_data = {
        offer_id: OfferData(
            offer=offer,
            requirements=requirements[offer_id],
            vectors=_matrix([lookup[item.text] for item in requirements[offer_id]]),
        )
        for offer in offers
        for offer_id in (str(offer["id"]),)
    }
    cv_data = {
        cv_id: [(kind, lookup[text]) for kind, text in units]
        for cv_id, units in evidence.items()
    }
    return offer_data, cv_data


def _matrix(rows: Sequence[Sequence[float]]) -> Any:
    import numpy as np

    return np.asarray(rows, dtype=np.float64)


def semantic_coverage(
    offer: OfferData,
    chunks: Sequence[tuple[str, Sequence[float]]],
    config: dict[str, Any],
) -> tuple[float, list[semantic.RequirementMatch]]:
    if not offer.requirements or not chunks:
        return 0.0, []
    vectors = _matrix([vector for _kind, vector in chunks])
    matches = semantic.score_requirements(
        offer.vectors,
        vectors,
        ["candidate"] * len(chunks),
        requirements=offer.requirements,
        config=config,
    )["candidate"]
    return semantic.aggregate(matches, config), matches


@dataclass
class SplitResult:
    offers: int
    pairs: int
    ndcg_11: float
    ndcg_20: float
    p5_11: float
    p5_20: float
    r20_11: float
    r20_20: float

    def row(self, label: str) -> dict[str, Any]:
        return {
            "label": label,
            "offers": self.offers,
            "pairs": self.pairs,
            "ndcg@10": [self.ndcg_11, self.ndcg_20],
            "p@5": [self.p5_11, self.p5_20],
            "r@20": [self.r20_11, self.r20_20],
        }


def evaluate_split(
    offer_ids: Sequence[str],
    pairs: Sequence[Pair],
    offer_data: dict[str, OfferData],
    cv_data: dict[str, list[tuple[str, Sequence[float]]]],
    cvs_by_id: dict[str, dict[str, Any]],
    *,
    weight: float,
    config: dict[str, Any],
) -> SplitResult:
    """Average the metrics over the offers of one split."""
    ndcg_11: list[float] = []
    ndcg_20: list[float] = []
    p5_11: list[float] = []
    p5_20: list[float] = []
    r20_11: list[float] = []
    r20_20: list[float] = []
    used_pairs = 0
    used_offers = 0

    for offer_id in offer_ids:
        offer = offer_data.get(offer_id)
        if offer is None:
            continue
        grades = {
            pair.cv_id: pair.grade
            for pair in pairs
            if pair.offer_id == offer_id and pair.cv_id in cvs_by_id
        }
        rows = []
        for cv_id, _grade in grades.items():
            coverage_value, _matches = semantic_coverage(
                offer, cv_data.get(cv_id) or [], config
            )
            components = skill_components(offer.offer, cvs_by_id[cv_id])
            rows.append(
                (
                    cv_id,
                    combine(components),
                    combine([*components, (weight, coverage_value)]),
                )
            )
        if not rows:
            continue
        used_offers += 1
        used_pairs += len(rows)
        ranked_11 = [
            cv_id
            for cv_id, score11, _score20 in sorted(
                rows, key=lambda row: (-row[1], row[0])
            )
        ]
        ranked_20 = [
            cv_id
            for cv_id, _score11, score20 in sorted(
                rows, key=lambda row: (-row[2], row[0])
            )
        ]
        ndcg_11.append(ndcg_at_k(ranked_11, grades))
        ndcg_20.append(ndcg_at_k(ranked_20, grades))
        p5_11.append(precision_at_k(ranked_11, grades))
        p5_20.append(precision_at_k(ranked_20, grades))
        r20_11.append(recall_at_k(ranked_11, grades))
        r20_20.append(recall_at_k(ranked_20, grades))

    return SplitResult(
        offers=used_offers,
        pairs=used_pairs,
        ndcg_11=_mean(ndcg_11),
        ndcg_20=_mean(ndcg_20),
        p5_11=_mean(p5_11),
        p5_20=_mean(p5_20),
        r20_11=_mean(r20_11),
        r20_20=_mean(r20_20),
    )


def tune(
    offer_ids: Sequence[str],
    pairs: Sequence[Pair],
    offer_data: dict[str, OfferData],
    cv_data: dict[str, list[tuple[str, Sequence[float]]]],
    cvs_by_id: dict[str, dict[str, Any]],
    *,
    top_k: int,
) -> tuple[dict[str, Any], float, float]:
    """Grid-search ``lo``/``hi`` and the semantic weight on tuning offers."""
    base = dict(semantic.SEMANTIC_CONFIG)
    best: tuple[float, dict[str, Any], float] | None = None
    for lo in LO_GRID:
        for offset in HI_OFFSETS:
            hi = round(lo + offset, 4)
            for weight in WEIGHT_GRID:
                config = {
                    **base,
                    "top_k": top_k,
                    "lo": {"title": lo, "summary": lo, "responsibility": lo},
                    "hi": {"title": hi, "summary": hi, "responsibility": hi},
                }
                result = evaluate_split(
                    offer_ids,
                    pairs,
                    offer_data,
                    cv_data,
                    cvs_by_id,
                    weight=weight,
                    config=config,
                )
                if result.offers == 0:
                    continue
                if best is None or result.ndcg_20 > best[0] + 1e-12:
                    best = (result.ndcg_20, config, weight)
    if best is None:
        raise SystemExit("no tuning offers to fit lo/hi on")
    return best[1], best[2], best[0]


def coverage_precision(
    pairs: Sequence[Pair],
    offer_data: dict[str, OfferData],
    cv_data: dict[str, list[tuple[str, Sequence[float]]]],
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Of the requirements marked evidenced, the fraction a human agreed with.

    Only pairs that carry ``evidenced`` labels are scored. Returns ``None``
    when the labels are absent: the metric is skipped, never guessed.
    """
    labelled = [pair for pair in pairs if pair.evidenced]
    if not labelled:
        return None
    flagged = 0
    agreed = 0
    for pair in labelled:
        offer = offer_data.get(pair.offer_id)
        if offer is None:
            continue
        _value, matches = semantic_coverage(
            offer, cv_data.get(pair.cv_id) or [], config
        )
        for match in matches:
            if not match.evidenced:
                continue
            flagged += 1
            if match.requirement.source_ref in pair.evidenced:
                agreed += 1
    if not flagged:
        return {"labelled_pairs": len(labelled), "flagged": 0, "precision": None}
    return {
        "labelled_pairs": len(labelled),
        "flagged": flagged,
        "precision": agreed / flagged,
    }


def correlation_with_bullets(
    pairs: Sequence[Pair],
    offer_data: dict[str, OfferData],
    cv_data: dict[str, list[tuple[str, Sequence[float]]]],
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Spearman between a candidate's semantic score and its bullet count."""
    xs: list[float] = []
    ys: list[float] = []
    for pair in pairs:
        offer = offer_data.get(pair.offer_id)
        chunks = cv_data.get(pair.cv_id) or []
        if offer is None or not chunks:
            continue
        value, _matches = semantic_coverage(offer, chunks, config)
        bullets = sum(1 for kind, _text in chunks if kind == "bullet")
        xs.append(value)
        ys.append(float(bullets))
    coefficient = spearman(xs, ys)
    if coefficient is None:
        return None
    return {"n": len(xs), "spearman": coefficient}


def _split_offers(
    offer_ids: Sequence[str], holdout: int
) -> tuple[list[str], list[str]]:
    ordered = sorted(set(offer_ids))
    if holdout <= 0:
        return ordered, []
    return ordered[:-holdout], ordered[-holdout:]


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _print_table(rows: Sequence[tuple[str, SplitResult]]) -> None:
    header = (
        f"{'split':<18}{'offers':>7}{'pairs':>7}"
        f"{'nDCG@10':>16}{'P@5':>16}{'R@20':>16}"
    )
    print(f"{header}")
    print(f"{'':<18}{'':>14}{'1.1 -> 2.0':>16}{'1.1 -> 2.0':>16}{'1.1 -> 2.0':>16}")
    for label, result in rows:
        print(
            f"{label:<18}{result.offers:>7}{result.pairs:>7}"
            f"{_fmt(result.ndcg_11) + ' -> ' + _fmt(result.ndcg_20):>16}"
            f"{_fmt(result.p5_11) + ' -> ' + _fmt(result.p5_20):>16}"
            f"{_fmt(result.r20_11) + ' -> ' + _fmt(result.r20_20):>16}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A/B matching-1.1 vs matching-2.0 on labelled pairs."
    )
    parser.add_argument("--pairs", type=Path, default=PAIRS_PATH)
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="binary labels.json instead of graded pairs.json",
    )
    parser.add_argument(
        "--allow-binary",
        action="store_true",
        help="accept binary labels; grades become 2/0 and nDCG loses resolution",
    )
    parser.add_argument("--holdout", type=int, default=2)
    parser.add_argument("--cv-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.labels is not None:
        if not args.allow_binary:
            parser.error("--labels needs --allow-binary (grades are degraded)")
        pairs = load_binary_labels(args.labels)
        label_source = f"binary labels from {args.labels.name} (grades 2/0)"
    else:
        if not args.pairs.exists():
            print(
                f"{args.pairs} does not exist. It must hold graded human "
                "judgements (see the module docstring); refusing to "
                "evaluate on unlabelled data.",
                file=sys.stderr,
            )
            return 2
        pairs = load_pairs(args.pairs)
        label_source = f"graded pairs from {args.pairs.name}"

    if not pairs:
        print("no labelled pairs to evaluate", file=sys.stderr)
        return 2
    if args.holdout < 2:
        print("--holdout must be at least 2 to report an A/B", file=sys.stderr)
        return 2

    offer_ids = sorted({pair.offer_id for pair in pairs})
    tuning_ids, holdout_ids = _split_offers(offer_ids, args.holdout)
    if len(tuning_ids) < 1 or len(holdout_ids) < 2:
        print(
            f"need at least 1 tuning and 2 held-out offers, got "
            f"{len(tuning_ids)} and {len(holdout_ids)}: no A/B reported",
            file=sys.stderr,
        )
        return 2

    cvs = load_cvs(limit=args.cv_limit)
    cvs_by_id = {str(cv["id"]): cv for cv in cvs}
    offers = [offer for offer in load_offers() if str(offer["id"]) in offer_ids]
    missing = sorted(set(offer_ids) - {str(offer["id"]) for offer in offers})
    if missing:
        print(f"missing offer files for: {', '.join(missing)}", file=sys.stderr)
        return 2

    try:
        encoder = Encoder()
    except Exception as exc:  # weights, disk, memory: all "cannot run this"
        print(f"encoder unavailable: {exc}", file=sys.stderr)
        return 2

    offer_data, cv_data = prepare(offers, cvs, encoder, args.batch_size)
    config, weight, tuning_ndcg = tune(
        tuning_ids, pairs, offer_data, cv_data, cvs_by_id, top_k=args.top_k
    )

    tuning = evaluate_split(
        tuning_ids,
        pairs,
        offer_data,
        cv_data,
        cvs_by_id,
        weight=weight,
        config=config,
    )
    heldout = evaluate_split(
        holdout_ids,
        pairs,
        offer_data,
        cv_data,
        cvs_by_id,
        weight=weight,
        config=config,
    )

    print(f"labels: {label_source}")
    if args.labels is not None:
        print(
            "WARNING: binary labels on the synthetic corpus. These numbers "
            "only exercise the plumbing; they are not evidence that 2.0 "
            "improves ranking."
        )
    print(
        f"tuned on {tuning.offers} offer(s): lo={config['lo']['title']:.2f} "
        f"hi={config['hi']['title']:.2f} weight={weight:.2f} "
        f"(tuning nDCG@10 {_fmt(tuning_ndcg)})"
    )
    print("held-out A/B (1.1 -> 2.0):")
    _print_table([("held-out", heldout)])
    print("\ntuning split, for reference only (the config was fitted on it):")
    _print_table([("tuning", tuning)])

    precision = coverage_precision(pairs, offer_data, cv_data, config)
    if precision is None:
        print(
            "coverage precision: skipped (no pair carries `evidenced` labels)"
        )
    elif precision["precision"] is None:
        print(
            f"coverage precision: skipped (0 requirements flagged evidenced "
            f"over {precision['labelled_pairs']} labelled pairs)"
        )
    else:
        print(
            f"coverage precision: {_fmt(precision['precision'])} "
            f"({precision['flagged']} flagged requirements, "
            f"{precision['labelled_pairs']} labelled pairs)"
        )

    correlation = correlation_with_bullets(pairs, offer_data, cv_data, config)
    if correlation is None:
        print("semantic score vs bullet count: skipped (fewer than 3 pairs)")
    else:
        print(
            f"semantic score vs bullet count: spearman "
            f"{correlation['spearman']:+.3f} over {correlation['n']} pairs"
        )

    if args.json is not None:
        payload = {
            "labels": label_source,
            "tuned": {
                "lo": config["lo"],
                "hi": config["hi"],
                "weight": weight,
                "top_k": args.top_k,
            },
            "heldout": heldout.row("heldout"),
            "tuning": tuning.row("tuning"),
            "coverage_precision": precision,
            "bullets_correlation": correlation,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
