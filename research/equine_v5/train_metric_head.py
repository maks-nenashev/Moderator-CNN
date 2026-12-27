"""
Equine V5 — Metric Learning Experiment M01.

Frozen DINOv2 embeddings.
Low-rank residual metric adapter.
Identity-disjoint development splits.
Supervised contrastive learning.
Validation-only early stopping.
"""

import csv
import json
import copy
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, roc_curve


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("runs/equine_v5/development_v1")
OUTPUT = Path("runs/equine_v5/metric_v1")

SEED = 42
DIM = 384
HIDDEN = 32
ALPHA = 0.25
TEMPERATURE = 0.10

LR = 0.003
WEIGHT_DECAY = 0.01
REGULARIZATION = 0.10

MAX_EPOCHS = 100
PATIENCE = 15

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)

assert not OUTPUT.exists(), "Metric V1 already exists."


# ============================================================
# DATASET
# ============================================================

with np.load(ROOT / "embeddings.npz") as data:

    X = torch.tensor(
        data["embeddings"], dtype=torch.float32
    )

    IDS = data["horse_ids"]
    SPLITS = data["splits"]

X = F.normalize(X, dim=1)

assert X.shape == (167, 384)

train_x = X[SPLITS == "train"]
train_ids = IDS[SPLITS == "train"]

val_x = X[SPLITS == "validation"]
val_ids = IDS[SPLITS == "validation"]

test_x = X[SPLITS == "test"]
test_ids = IDS[SPLITS == "test"]

assert not set(train_ids) & set(val_ids)
assert not set(train_ids) & set(test_ids)
assert not set(val_ids) & set(test_ids)


# ============================================================
# METRIC ADAPTER
# ============================================================

class EquineMetricAdapter(nn.Module):

    def __init__(self):

        super().__init__()

        self.down = nn.Linear(
            DIM, HIDDEN, bias=False
        )

        self.up = nn.Linear(
            HIDDEN, DIM, bias=False
        )

        # Initially identical to frozen DINOv2.
        nn.init.zeros_(self.up.weight)

    def forward(self, x):

        residual = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + ALPHA * residual,
            dim=1
        )


model = EquineMetricAdapter()

print("\n===== EQUINE METRIC LEARNING =====")

print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters())
)

print("Train images:", len(train_x))
print("Validation images:", len(val_x))
print("Test images:", len(test_x))


# ============================================================
# SUPERVISED CONTRASTIVE LOSS
# ============================================================

label_map = {
    hid: idx
    for idx, hid in enumerate(sorted(set(train_ids)))
}

labels = torch.tensor([
    label_map[hid] for hid in train_ids
])

counts = Counter(train_ids)

anchor_weights = torch.tensor([
    1.0 / counts[hid] for hid in train_ids
])

anchor_weights /= anchor_weights.sum()


def supervised_contrastive(z):

    n = len(z)

    diagonal = torch.eye(n, dtype=torch.bool)

    positive = (
        labels[:, None] == labels[None, :]
    ) & ~diagonal

    logits = (z @ z.T) / TEMPERATURE

    denominator = torch.logsumexp(
        logits.masked_fill(diagonal, float("-inf")),
        dim=1
    )

    log_prob = logits - denominator[:, None]

    per_anchor = -(
        (log_prob * positive).sum(dim=1)
        / positive.sum(dim=1).clamp(min=1)
    )

    return (per_anchor * anchor_weights).sum()


# ============================================================
# VERIFICATION METRICS
# ============================================================

def pair_metrics(y, scores):

    fpr, tpr, _ = roc_curve(
        y, scores, drop_intermediate=False
    )

    fnr = 1 - tpr

    idx = np.argmin(np.abs(fpr - fnr))

    return {
        "pairs": int(len(y)),
        "genuine_pairs": int(np.sum(y == 1)),
        "impostor_pairs": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "eer_approx": float((fpr[idx] + fnr[idx]) / 2),
        "tar_at_far_1pct": float(
            np.max(tpr[fpr <= 0.01])
        )
    }


def evaluate_embeddings(z, ids):

    z = z.detach().cpu().numpy()

    similarity = z @ z.T

    a, b = np.triu_indices(len(z), k=1)

    y = (ids[a] == ids[b]).astype(int)
    scores = similarity[a, b]

    return pair_metrics(y, scores)


# ============================================================
# BASELINE AND EARLY STOPPING
# ============================================================

baseline_val = evaluate_embeddings(val_x, val_ids)

best_auc = baseline_val["roc_auc"]

best_state = copy.deepcopy(model.state_dict())
best_epoch = 0

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

history = []

print("\nBaseline validation AUC:", best_auc)

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()
    optimizer.zero_grad()

    z = model(train_x)

    contrastive = supervised_contrastive(z)

    drift = (
        (z - train_x).square().sum(dim=1).mean()
    )

    loss = contrastive + REGULARIZATION * drift

    loss.backward()
    optimizer.step()

    model.eval()

    with torch.no_grad():

        train_metrics = evaluate_embeddings(
            model(train_x), train_ids
        )

        val_metrics = evaluate_embeddings(
            model(val_x), val_ids
        )

    val_auc = val_metrics["roc_auc"]

    history.append({
        "epoch": epoch,
        "loss": float(loss.item()),
        "train_auc": train_metrics["roc_auc"],
        "validation_auc": val_auc
    })

    if val_auc > best_auc + 1e-8:

        best_auc = val_auc
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch

    print(
        f"Epoch {epoch:03d} | "
        f"loss={loss.item():.5f} | "
        f"train_auc={train_metrics['roc_auc']:.5f} | "
        f"val_auc={val_auc:.5f} | "
        f"best_epoch={best_epoch}"
    )

    if epoch - best_epoch >= PATIENCE:

        print("Early stopping")
        break


# ============================================================
# LOCK SELECTED MODEL
# ============================================================

model.load_state_dict(best_state)
model.eval()

OUTPUT.mkdir(parents=True)

config = {
    "seed": SEED,
    "input_dimension": DIM,
    "hidden_dimension": HIDDEN,
    "alpha": ALPHA,
    "temperature": TEMPERATURE,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "regularization": REGULARIZATION,
    "selected_epoch": best_epoch,
    "selected_validation_auc": best_auc
}

torch.save({
    "state_dict": model.state_dict(),
    "config": config
}, OUTPUT / "metric_head.pt")

with (OUTPUT / "history.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=history[0].keys()
    )

    writer.writeheader()
    writer.writerows(history)


# ============================================================
# INTERNAL TEST EVALUATION
# ============================================================

with torch.no_grad():

    development_metrics = {
        "validation_baseline":
            evaluate_embeddings(val_x, val_ids),
        "validation_adapted":
            evaluate_embeddings(model(val_x), val_ids),
        "internal_test_baseline":
            evaluate_embeddings(test_x, test_ids),
        "internal_test_adapted":
            evaluate_embeddings(model(test_x), test_ids)
    }

(OUTPUT / "development_metrics.json").write_text(
    json.dumps(development_metrics, indent=2)
)


# ============================================================
# EXTERNAL EVALUATION — HAF 2024
# ============================================================

HAF = Path("runs/haf2024/dino_v1")

with np.load(HAF / "embeddings.npz") as data:

    haf_x = torch.tensor(
        data["embeddings"],
        dtype=torch.float32
    )

    haf_paths = data["paths"].tolist()

haf_x = F.normalize(haf_x, dim=1)

with torch.no_grad():

    haf_z = model(haf_x)

haf_pairs_file = (
    Path.home()
    / "Downloads/equine_datasets/haf2024/evaluation_v1"
    / "pairs.csv"
)

with haf_pairs_file.open(newline="") as f:
    haf_pairs = list(csv.DictReader(f))

assert len(haf_pairs) == 1936

lookup = {
    path: idx for idx, path in enumerate(haf_paths)
}

haf_results = []

for pair in haf_pairs:

    q = lookup[pair["query_path"]]
    g = lookup[pair["gallery_path"]]

    haf_results.append({
        **pair,
        "baseline_score": float(
            torch.dot(haf_x[q], haf_x[g])
        ),
        "adapted_score": float(
            torch.dot(haf_z[q], haf_z[g])
        )
    })


def external_metrics(rows, score_key):

    y = np.array([int(r["label"]) for r in rows])
    scores = np.array([r[score_key] for r in rows])

    metrics = pair_metrics(y, scores)

    queries = defaultdict(list)

    for row in rows:
        queries[row["query_path"]].append(row)

    ranks = []
    aps = []

    for candidates in queries.values():

        ranked = sorted(
            candidates,
            key=lambda r: (
                -r[score_key], r["gallery_path"]
            )
        )

        correct = np.array([
            int(r["label"]) for r in ranked
        ])

        precision = (
            np.cumsum(correct)
            / np.arange(1, len(correct) + 1)
        )

        aps.append(
            float(
                (precision * correct).sum()
                / correct.sum()
            )
        )

        identity_scores = {}

        for item in ranked:

            hid = item["gallery_id"]

            identity_scores[hid] = max(
                identity_scores.get(hid, -np.inf),
                item[score_key]
            )

        ordered = sorted(
            identity_scores,
            key=lambda hid: (
                -identity_scores[hid], hid
            )
        )

        ranks.append(
            ordered.index(ranked[0]["query_id"]) + 1
        )

    ranks = np.array(ranks)

    metrics.update({
        "rank_1": float(np.mean(ranks <= 1)),
        "rank_5": float(np.mean(ranks <= 5)),
        "image_map": float(np.mean(aps))
    })

    return metrics


cross = [
    r for r in haf_results
    if int(r["query_id"]) <= 9
    and int(r["gallery_id"]) <= 9
]

metrics = {
    "config": config,
    "development": development_metrics,
    "haf_baseline": external_metrics(
        haf_results, "baseline_score"
    ),
    "haf_adapted": external_metrics(
        haf_results, "adapted_score"
    ),
    "haf_cross_condition_baseline": external_metrics(
        cross, "baseline_score"
    ),
    "haf_cross_condition_adapted": external_metrics(
        cross, "adapted_score"
    ),
    "checkpoint_sha256": hashlib.sha256(
        (OUTPUT / "metric_head.pt").read_bytes()
    ).hexdigest()
}

with (OUTPUT / "haf_pair_scores.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=haf_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(haf_results)

np.savez_compressed(
    OUTPUT / "haf_adapted_embeddings.npz",
    paths=np.array(haf_paths),
    embeddings=haf_z.cpu().numpy()
)

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== FINAL METRIC LEARNING RESULTS =====")
print(json.dumps(metrics, indent=2))
print("\n===== EXPERIMENT COMPLETE =====")

