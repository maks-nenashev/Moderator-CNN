"""
Equine V5 — Learned Score Fusion V1.

Identity-disjoint development splits.
Regularized logistic regression.
Training-only feature normalization.
Validation-only threshold selection.
Fixed-threshold internal and external evaluation.
"""

import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("runs/equine_v5/fusion_features_v1")
OUTPUT = Path("runs/equine_v5/fusion_model_v3")

TARGET_FAR = 0.01
TOP_K = 3
SEED = 42

assert not OUTPUT.exists()


def read_csv(path):

    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



rows = read_csv(ROOT / "pair_features.csv")

# Load the previously locked metric adapter.

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

adapter_path = Path(
    "runs/equine_v5/metric_v1/metric_head.pt"
)

checkpoint = torch.load(
    adapter_path,
    map_location="cpu",
    weights_only=True
)

adapter_config = checkpoint["config"]


class EquineMetricAdapter(nn.Module):

    def __init__(self):

        super().__init__()

        dim = adapter_config["input_dimension"]
        hidden = adapter_config["hidden_dimension"]

        self.down = nn.Linear(
            dim, hidden, bias=False
        )

        self.up = nn.Linear(
            hidden, dim, bias=False
        )

    def forward(self, x):

        residual = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + adapter_config["alpha"] * residual,
            dim=1
        )


adapter = EquineMetricAdapter()

adapter.load_state_dict(
    checkpoint["state_dict"],
    strict=True
)

adapter.eval()

with np.load(
    "runs/equine_v5/development_v1/embeddings.npz"
) as data:

    embeddings = torch.tensor(
        data["embeddings"],
        dtype=torch.float32
    )

    paths = data["paths"].tolist()

with torch.no_grad():

    embeddings = F.normalize(embeddings, dim=1)
    adapted = adapter(embeddings).cpu().numpy()

lookup = {
    path: idx for idx, path in enumerate(paths)
}

for row in rows:

    a = lookup[row["image_a"]]
    b = lookup[row["image_b"]]

    row["dino_score"] = float(
        np.dot(adapted[a], adapted[b])
    )

print("Adapted development scores prepared.")


assert len(rows) == 1716

development = {
    split: [r for r in rows if r["split"] == split]
    for split in ["train", "validation", "test"]
}

assert len(development["train"]) == 692
assert len(development["validation"]) == 496
assert len(development["test"]) == 528


# ============================================================
# IDENTITY SPLIT AUDIT
# ============================================================

identity_sets = {
    split: {
        r[key]
        for r in records
        for key in ["id_a", "id_b"]
    }
    for split, records in development.items()
}

assert not identity_sets["train"] & identity_sets["validation"]
assert not identity_sets["train"] & identity_sets["test"]
assert not identity_sets["validation"] & identity_sets["test"]


# ============================================================
# FEATURE MATRIX
# ============================================================

def feature_matrix(records):

    x = np.array([
        [
            float(r["dino_score"]),
            np.log1p(float(r["inliers_count"]))
        ]
        for r in records
    ])

    y = np.array([
        int(r["label"]) for r in records
    ])

    assert np.isfinite(x).all()

    return x, y


train_x, train_y = feature_matrix(
    development["train"]
)

val_x, val_y = feature_matrix(
    development["validation"]
)

test_x, test_y = feature_matrix(
    development["test"]
)


# ============================================================
# TRAIN FUSION MODEL
# ============================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=SEED
    ))
])


# Inverse probability weighting.

training_rows = development["train"]

training_images = {
    r[key]
    for r in training_rows
    for key in ["image_a", "image_b"]
}

n_images = len(training_images)

total_possible = n_images * (n_images - 1) // 2

n_positive = int(np.sum(train_y == 1))

n_negative = total_possible - n_positive

hard_count = sum(
    r["sampling"] == "hard_negative"
    for r in training_rows
)

random_count = sum(
    r["sampling"] == "random_negative"
    for r in training_rows
)

assert random_count > 0

random_weight = (
    (n_negative - hard_count) / random_count
)

weights = np.array([
    random_weight
    if row["sampling"] == "random_negative"
    else 1.0
    for row in training_rows
])

assert np.isclose(weights.sum(), total_possible)

weights /= weights.mean()

print("\n===== SAMPLING CORRECTION =====")
print("Full training pairs:", total_possible)
print("Genuine pairs:", n_positive)
print("Impostor pairs:", n_negative)
print("Hard negatives:", hard_count)
print("Random negatives:", random_count)
print("Random negative IPW:", random_weight)

model.fit(
    train_x,
    train_y,
    scaler__sample_weight=weights,
    classifier__sample_weight=weights
)


classifier = model.named_steps["classifier"]
scaler = model.named_steps["scaler"]

print("\n===== TRAINED FUSION MODEL =====")
print("Standardized coefficients:", classifier.coef_.tolist())
print("Intercept:", classifier.intercept_.tolist())
print("Train samples:", len(train_y))

# Decision function is used as a score.
# It is not assumed to be a calibrated probability.

def all_scores(x):

    return {
        "dino": x[:, 0],
        "loftr": x[:, 1],
        "fusion": model.decision_function(x)
    }


# ============================================================
# THRESHOLD SELECTION: VALIDATION ONLY
# ============================================================

def select_threshold(y, scores):

    fpr, tpr, thresholds = roc_curve(
        y, scores, drop_intermediate=False
    )

    eligible = np.flatnonzero(fpr <= TARGET_FAR)

    best_tpr = np.max(tpr[eligible])

    index = next(
        i for i in eligible
        if tpr[i] == best_tpr
    )

    threshold = float(thresholds[index])

    if not np.isfinite(threshold):

        threshold = float(
            np.nextafter(np.max(scores), np.inf)
        )

    return threshold


thresholds = {
    name: select_threshold(val_y, scores)
    for name, scores in all_scores(val_x).items()
}


# ============================================================
# LOCK MODEL AND THRESHOLDS
# BEFORE TEST / HAF EVALUATION
# ============================================================

OUTPUT.mkdir(parents=True)

joblib.dump(model, OUTPUT / "fusion_model.joblib")

config = {
    
    "seed": SEED,
    
    "metric_adapter_sha256": sha256(adapter_path),
    "sampling_correction": "inverse_probability_weighting",

    "full_training_pair_count": total_possible,
    "random_negative_weight": random_weight,

    "target_validation_far": TARGET_FAR,
    "top_k_images": TOP_K,
    "regularization_C": 1.0,
    "features": [
        "adapted_dino_cosine",
        "log1p_loftr_inliers"
    ],
    "standardized_coefficients":
        classifier.coef_[0].tolist(),
    "intercept":
        float(classifier.intercept_[0]),
    "training_feature_mean":
        scaler.mean_.tolist(),
    "training_feature_scale":
        scaler.scale_.tolist(),
    "fixed_thresholds": thresholds,
    "training_features_sha256":
        sha256(ROOT / "pair_features.csv")
}

(OUTPUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n===== LOCKED THRESHOLDS =====")
print(json.dumps(thresholds, indent=2))


# ============================================================
# VERIFICATION METRICS
# ============================================================

def evaluate(y, scores, threshold):

    fpr, tpr, _ = roc_curve(
        y, scores, drop_intermediate=False
    )

    fnr = 1 - tpr

    index = np.argmin(
        np.abs(fpr - fnr)
    )

    accepted = scores >= threshold

    return {
        "pairs": int(len(y)),
        "genuine_pairs": int(np.sum(y == 1)),
        "impostor_pairs": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "eer_approx": float(
            (fpr[index] + fnr[index]) / 2
        ),

        # Descriptive ROC operating point.
        "roc_tar_at_far_1pct": float(
            np.max(tpr[fpr <= TARGET_FAR])
        ),

        # Actual transferred validation threshold.
        "fixed_threshold": float(threshold),
        "fixed_threshold_tar": float(
            np.mean(accepted[y == 1])
        ),
        "fixed_threshold_far": float(
            np.mean(accepted[y == 0])
        ),
        "fixed_threshold_frr": float(
            np.mean(~accepted[y == 1])
        ),
        "true_accepts": int(
            np.sum(accepted & (y == 1))
        ),
        "false_accepts": int(
            np.sum(accepted & (y == 0))
        )
    }


def evaluate_methods(x, y):

    return {
        name: evaluate(y, scores, thresholds[name])
        for name, scores in all_scores(x).items()
    }


metrics = {
    "config": config,
    "validation": evaluate_methods(val_x, val_y),
    "internal_test": evaluate_methods(test_x, test_y)
}


# ============================================================
# EXTERNAL DATA — HAF 2024
# ============================================================

dino_rows = read_csv(
    Path("runs/equine_v5/metric_v1/haf_pair_scores.csv")
)

loftr_rows = read_csv(
    Path("runs/haf2024/loftr_v1/pair_scores.csv")
)

assert len(dino_rows) == 1936
assert len(loftr_rows) == 1936

geometry = {
    (r["query_path"], r["gallery_path"]): r
    for r in loftr_rows
}

haf_rows = []

for row in dino_rows:

    key = (
        row["query_path"],
        row["gallery_path"]
    )

    match = geometry[key]

    assert row["label"] == match["label"]
    assert row["query_id"] == match["query_id"]
    assert row["gallery_id"] == match["gallery_id"]

    haf_rows.append({
        **row,
        "dino_score": float(row["adapted_score"]),
        "inliers_count": int(match["inliers_count"])
    })

haf_x, haf_y = feature_matrix(haf_rows)

fusion_scores = model.decision_function(haf_x)

for row, score in zip(haf_rows, fusion_scores):
    row["fusion_score"] = float(score)

metrics["haf_full_cohort"] = evaluate_methods(
    haf_x, haf_y
)

cross_rows = [
    r for r in haf_rows
    if int(r["query_id"]) <= 9
    and int(r["gallery_id"]) <= 9
]

cross_x, cross_y = feature_matrix(cross_rows)

metrics["haf_cross_condition"] = evaluate_methods(
    cross_x, cross_y
)


# ============================================================
# HAF TOP-K FUSION CASCADE
# ============================================================

def evaluate_search(records, unknown=False):

    queries = defaultdict(list)

    for row in records:
        queries[row["query_path"]].append(row)

    outcomes = []

    for query, candidates in queries.items():

        true_id = candidates[0]["query_id"]

        if unknown:

            candidates = [
                r for r in candidates
                if r["gallery_id"] != true_id
            ]

        scores = np.array([
            r["dino_score"] for r in candidates
        ])

        indices = np.argsort(scores)[::-1][:TOP_K]

        selected = [
            candidates[i] for i in indices
        ]

        winner = max(
            selected,
            key=lambda r: r["fusion_score"]
        )

        accepted = (
            winner["fusion_score"]
            >= thresholds["fusion"]
        )

        correct = (
            winner["gallery_id"] == true_id
        )

        if not accepted:
            outcome = "REJECTED"
        elif correct:
            outcome = "CORRECT_ACCEPT"
        else:
            outcome = "WRONG_ACCEPT"

        outcomes.append({
            "query_path": query,
            "true_id": true_id,
            "winner_id": winner["gallery_id"],
            "winner_score": winner["fusion_score"],
            "winner_correct": correct,
            "accepted": accepted,
            "outcome": outcome
        })

    n = len(outcomes)

    counts = Counter(
        r["outcome"] for r in outcomes
    )

    accepted_count = (
        counts["CORRECT_ACCEPT"]
        + counts["WRONG_ACCEPT"]
    )

    summary = {
        "queries": n,
        "unthresholded_rerank_accuracy": float(
            np.mean([
                r["winner_correct"] for r in outcomes
            ])
        ),
        "correct_accepts": counts["CORRECT_ACCEPT"],
        "wrong_accepts": counts["WRONG_ACCEPT"],
        "rejected": counts["REJECTED"],
        "correct_accept_rate":
            counts["CORRECT_ACCEPT"] / n,
        "wrong_accept_rate":
            counts["WRONG_ACCEPT"] / n,
        "rejection_rate":
            counts["REJECTED"] / n,
        "accepted_precision": (
            counts["CORRECT_ACCEPT"] / accepted_count
            if accepted_count else None
        )
    }

    return summary, outcomes


full_search, full_outcomes = evaluate_search(haf_rows)

cross_search, cross_outcomes = evaluate_search(cross_rows)

unknown_search, unknown_outcomes = evaluate_search(
    haf_rows,
    unknown=True
)

metrics["haf_fusion_cascade"] = full_search
metrics["haf_cross_condition_cascade"] = cross_search
metrics["haf_simulated_unknown"] = unknown_search


# ============================================================
# SAVE RESULTS
# ============================================================

for filename, records in [
    ("haf_pair_scores.csv", haf_rows),
    ("haf_query_outcomes.csv", full_outcomes),
    ("haf_cross_condition_outcomes.csv", cross_outcomes),
    ("haf_simulated_unknown_outcomes.csv", unknown_outcomes)
]:

    with (OUTPUT / filename).open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== FINAL FUSION METRICS =====")
print(json.dumps(metrics, indent=2))

print("\n===== FUSION EXPERIMENT COMPLETE =====")
print("Output:", OUTPUT)

