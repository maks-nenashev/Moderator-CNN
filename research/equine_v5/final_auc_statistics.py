"""
Paired identity-block bootstrap for HAF verification.

Genuine-pair weights:
    identity multiplicity.

Impostor-pair weights:
    product of both identity multiplicities.

Conditional on available images and videos.
Exploratory percentile confidence intervals.
"""

import csv
import json
from pathlib import Path

import numpy as np


OUTPUT = Path("runs/equine_v5/final_statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOTSTRAP = 5000

rng = np.random.default_rng(SEED)


def load_scores(path, field):

    with Path(path).open(newline="") as f:

        return {
            (r["query_path"], r["gallery_path"]): r
            for r in csv.DictReader(f)
        }


sources = {
    "frozen_dino": (
        "runs/haf2024/dino_v1/pair_scores.csv",
        "score"
    ),
    "loftr": (
        "runs/haf2024/loftr_v1/pair_scores.csv",
        "inliers_count"
    ),
    "metric_adapter": (
        "runs/equine_v5/metric_v1/haf_pair_scores.csv",
        "adapted_score"
    ),
    "fusion_v1": (
        "runs/equine_v5/fusion_model_v1/haf_pair_scores.csv",
        "fusion_score"
    ),
    "fusion_v2": (
        "runs/equine_v5/fusion_model_v2/haf_pair_scores.csv",
        "fusion_score"
    ),
    "fusion_v3": (
        "runs/equine_v5/fusion_model_v3/haf_pair_scores.csv",
        "fusion_score"
    )
}

tables = {
    name: load_scores(path, field)
    for name, (path, field) in sources.items()
}

reference = tables["frozen_dino"]
keys = sorted(reference)

assert len(keys) == 1936

for name, table in tables.items():

    assert set(table) == set(keys), name

    for key in keys:

        assert table[key]["label"] == reference[key]["label"]
        assert table[key]["query_id"] == reference[key]["query_id"]
        assert table[key]["gallery_id"] == reference[key]["gallery_id"]

y = np.array([
    int(reference[k]["label"]) for k in keys
])

query_ids = np.array([
    int(reference[k]["query_id"]) for k in keys
])

gallery_ids = np.array([
    int(reference[k]["gallery_id"]) for k in keys
])

scores = {
    name: np.array([
        float(tables[name][key][sources[name][1]])
        for key in keys
    ])
    for name in sources
}


def auc_bootstrap(mask):

    yy = y[mask]

    q = query_ids[mask]
    g = gallery_ids[mask]

    unique_ids = sorted(set(q) | set(g))

    mapping = {
        hid: idx for idx, hid in enumerate(unique_ids)
    }

    qi = np.array([mapping[v] for v in q])
    gi = np.array([mapping[v] for v in g])

    prepared = {}

    for name, vector in scores.items():

        _, groups = np.unique(
            vector[mask],
            return_inverse=True
        )

        prepared[name] = (
            groups,
            int(groups.max()) + 1
        )

    def weighted_auc(weights, groups, count):

        positive = np.bincount(
            groups,
            weights=weights * yy,
            minlength=count
        )

        negative = np.bincount(
            groups,
            weights=weights * (1 - yy),
            minlength=count
        )

        denominator = positive.sum() * negative.sum()

        if denominator <= 0:
            return np.nan

        concordant = (
            positive
            * (np.cumsum(negative) - 0.5 * negative)
        ).sum()

        return float(concordant / denominator)

    point = {
        name: weighted_auc(
            np.ones(len(yy)), groups, count
        )
        for name, (groups, count) in prepared.items()
    }

    observations = {
        name: [] for name in prepared
    }

    k = len(unique_ids)

    for _ in range(N_BOOTSTRAP):

        sampled = rng.integers(0, k, size=k)

        multiplicity = np.bincount(
            sampled, minlength=k
        )

        weights = np.where(
            qi == gi,
            multiplicity[qi],
            multiplicity[qi] * multiplicity[gi]
        )

        for name, (groups, count) in prepared.items():

            observations[name].append(
                weighted_auc(weights, groups, count)
            )

    result = {
        "identities": k,
        "pairs": int(mask.sum()),
        "bootstrap_replicates": N_BOOTSTRAP,
        "models": {},
        "paired_differences": {}
    }

    for name, values in observations.items():

        values = np.array(values)

        result["models"][name] = {
            "auc": point[name],
            "ci95": np.nanpercentile(
                values, [2.5, 97.5]
            ).tolist()
        }

    comparisons = [
        ("metric_adapter", "frozen_dino"),
        ("fusion_v2", "frozen_dino"),
        ("fusion_v2", "fusion_v1"),
        ("fusion_v3", "metric_adapter"),
        ("fusion_v3", "frozen_dino")
    ]

    for a, b in comparisons:

        delta = (
            np.array(observations[a])
            - np.array(observations[b])
        )

        result["paired_differences"][f"{a}_minus_{b}"] = {
            "delta_auc": point[a] - point[b],
            "ci95": np.nanpercentile(
                delta, [2.5, 97.5]
            ).tolist()
        }

    return result


result = {
    "full_cohort": auc_bootstrap(
        np.ones(len(y), dtype=bool)
    ),
    "cross_condition_subset": auc_bootstrap(
        (query_ids <= 9) & (gallery_ids <= 9)
    )
}

(OUTPUT / "auc_bootstrap.json").write_text(
    json.dumps(result, indent=2)
)

print(json.dumps(result, indent=2))

print("\n===== FINAL AUC STATISTICS COMPLETE =====")

