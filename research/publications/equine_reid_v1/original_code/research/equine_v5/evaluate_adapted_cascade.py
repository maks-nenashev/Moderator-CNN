"""
HAF-E03: Cached production-equivalent cascade.

Evaluation on provided head crops.
No detector inference, retraining or threshold optimization.
"""

import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DINO = Path("runs/equine_v5/metric_v1/haf_pair_scores.csv")
LOFTR = Path("runs/haf2024/loftr_v1/pair_scores.csv")

OUTPUT = Path("runs/equine_v5/metric_cascade_v1")

TOP_K = 3
THRESHOLD = 14

assert not OUTPUT.exists(), "Cascade result already exists"


def read_csv(path):

    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================
# JOIN CACHED SCORES
# ============================================================

dino_rows = read_csv(DINO)
loftr_rows = read_csv(LOFTR)

assert len(dino_rows) == 1936
assert len(loftr_rows) == 1936

geometry = {
    (r["query_path"], r["gallery_path"]): r
    for r in loftr_rows
}

assert len(geometry) == 1936

queries = defaultdict(list)

for row in dino_rows:

    key = (row["query_path"], row["gallery_path"])

    match = geometry[key]

    assert row["label"] == match["label"]
    assert row["query_id"] == match["query_id"]
    assert row["gallery_id"] == match["gallery_id"]

    queries[row["query_path"]].append({
        **row,
        "dino_score": float(row["adapted_score"]),
        "inliers": int(match["inliers_count"]),
        "loftr_latency_ms": float(match["latency_ms"])
    })

assert len(queries) == 44


# ============================================================
# PRODUCTION CASCADE SIMULATION
# ============================================================

def evaluate(groups, subset=False, exclude_true=False):

    results = []

    for query_path, candidates in groups.items():

        true_id = candidates[0]["query_id"]

        if subset:
            if int(true_id) > 9:
                continue

            candidates = [
                c for c in candidates
                if int(c["gallery_id"]) <= 9
            ]

        if exclude_true:

            candidates = [
                c for c in candidates
                if c["gallery_id"] != true_id
            ]

        assert candidates

        scores = np.array([
            c["dino_score"] for c in candidates
        ])

        # Existing production retrieval ordering:
        indices = np.argsort(scores)[::-1][:TOP_K]

        selected = [candidates[i] for i in indices]

        # Highest inlier count, preserving DINO order
        # when geometric scores are tied.
        winner = max(
            selected,
            key=lambda c: c["inliers"]
        )

        accepted = winner["inliers"] >= THRESHOLD
        correct = winner["gallery_id"] == true_id

        if not accepted:
            outcome = "REJECTED"
        elif correct:
            outcome = "CORRECT_ACCEPT"
        else:
            outcome = "WRONG_ACCEPT"

        results.append({
            "query_path": query_path,
            "true_id": true_id,
            "dino_top1_id": selected[0]["gallery_id"],
            "dino_top1_correct": (
                selected[0]["gallery_id"] == true_id
            ),
            "true_id_in_top3": any(
                c["gallery_id"] == true_id for c in selected
            ),
            "candidate_ids": "|".join(
                c["gallery_id"] for c in selected
            ),
            "candidate_inliers": "|".join(
                str(c["inliers"]) for c in selected
            ),
            "reranked_id": winner["gallery_id"],
            "reranked_correct": correct,
            "max_inliers": winner["inliers"],
            "accepted": accepted,
            "matched_id": (
                winner["gallery_id"] if accepted else ""
            ),
            "outcome": outcome,
            "loftr_latency_sum_ms": sum(
                c["loftr_latency_ms"] for c in selected
            )
        })

    return results


# ============================================================
# QUERY-LEVEL METRICS
# ============================================================

def summarize(rows):

    n = len(rows)

    counts = Counter(r["outcome"] for r in rows)

    accepted = counts["CORRECT_ACCEPT"] + counts["WRONG_ACCEPT"]

    correct_ranked = sum(
        r["reranked_correct"] for r in rows
    )

    return {
        "queries": n,
        "dino_rank1": (
            sum(r["dino_top1_correct"] for r in rows) / n
        ),
        "candidate_recall_top3_images": (
            sum(r["true_id_in_top3"] for r in rows) / n
        ),
        "unthresholded_rerank_accuracy": correct_ranked / n,
        "correct_accepts": counts["CORRECT_ACCEPT"],
        "wrong_accepts": counts["WRONG_ACCEPT"],
        "rejected": counts["REJECTED"],
        "correct_accept_rate": counts["CORRECT_ACCEPT"] / n,
        "wrong_accept_rate": counts["WRONG_ACCEPT"] / n,
        "rejection_rate": counts["REJECTED"] / n,
        "accepted_precision": (
            counts["CORRECT_ACCEPT"] / accepted
            if accepted else None
        ),
        "mean_cached_loftr_latency_sum_ms": float(
            np.mean([
                r["loftr_latency_sum_ms"] for r in rows
            ])
        )
    }


full = evaluate(queries)

cross = evaluate(
    queries,
    subset=True
)

# Counterfactual unknown-identity search:
# remove the query's own identity from gallery.
unknown = evaluate(
    queries,
    exclude_true=True
)

metrics = {
    "experiment": "EQUINE-V5-M02",
    "top_k_images": TOP_K,
    "inlier_threshold": THRESHOLD,
    "dino_scores_sha256": sha256(DINO),
    "loftr_scores_sha256": sha256(LOFTR),
    "full_cohort": summarize(full),
    "cross_condition_subset": summarize(cross),
    "simulated_unknown_identity": {
        "queries": len(unknown),
        "false_accepts": sum(r["accepted"] for r in unknown),
        "false_accept_rate": float(
            np.mean([r["accepted"] for r in unknown])
        ),
        "correct_rejection_rate": float(
            np.mean([not r["accepted"] for r in unknown])
        )
    }
}


# ============================================================
# SAVE ARTIFACTS
# ============================================================

OUTPUT.mkdir(parents=True)

for filename, rows in [
    ("full_queries.csv", full),
    ("cross_condition_queries.csv", cross),
    ("simulated_unknown_queries.csv", unknown)
]:

    with (OUTPUT / filename).open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== HAF-E03 FINAL METRICS =====")
print(json.dumps(metrics, indent=2))

print("\n===== EXPERIMENT COMPLETE =====")
print("Output:", OUTPUT)

