"""
Equine V5 — fixed pair protocol for score fusion.

Identity-disjoint train / validation / test.
All genuine training pairs.
Hard and random negative sampling.
Exhaustive validation and internal test pairs.
"""

import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path("runs/equine_v5/development_v1")
OUTPUT = Path("runs/equine_v5/fusion_features_v1")

SEED = 42
NEGATIVE_RATIO = 3

assert not OUTPUT.exists()

rng = np.random.default_rng(SEED)

with np.load(ROOT / "embeddings.npz") as data:

    X = data["embeddings"]
    paths = data["paths"]
    ids = data["horse_ids"]
    splits = data["splits"]

X = X / np.linalg.norm(X, axis=1, keepdims=True)

similarities = X @ X.T

rows = []

for split in ["train", "validation", "test"]:

    indices = np.flatnonzero(splits == split)

    positive = []
    negative = []

    for pos, a in enumerate(indices):

        for b in indices[pos + 1:]:

            label = int(ids[a] == ids[b])

            row = {
                "split": split,
                "image_a": str(paths[a]),
                "image_b": str(paths[b]),
                "id_a": str(ids[a]),
                "id_b": str(ids[b]),
                "label": label,
                "dino_score": float(similarities[a, b]),
                "sampling": "genuine" if label else "impostor"
            }

            if label:
                positive.append(row)
            else:
                negative.append(row)

    if split == "train":

        count = min(
            len(negative),
            NEGATIVE_RATIO * len(positive)
        )

        hard_count = count // 2

        negative.sort(
            key=lambda r: r["dino_score"],
            reverse=True
        )

        hard = negative[:hard_count]

        for row in hard:
            row["sampling"] = "hard_negative"

        rest = negative[hard_count:]

        selected = rng.choice(
            len(rest),
            size=count - hard_count,
            replace=False
        )

        random_negatives = [
            rest[i] for i in selected
        ]

        for row in random_negatives:
            row["sampling"] = "random_negative"

        negative = hard + random_negatives

    rows.extend(positive + negative)

    print(
        f"{split:12s} "
        f"genuine={len(positive):4d} "
        f"impostor={len(negative):4d} "
        f"total={len(positive)+len(negative):4d}"
    )

OUTPUT.mkdir(parents=True)

for index, row in enumerate(rows):
    row["pair_idx"] = index

with (OUTPUT / "pair_protocol.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)

summary = {
    "seed": SEED,
    "negative_ratio": NEGATIVE_RATIO,
    "total_pairs": len(rows),
    "counts": dict(Counter(
        f"{r['split']}_{r['sampling']}" for r in rows
    )),
    "estimated_runtime_minutes_at_1_5s": (
        len(rows) * 1.5 / 60
    )
}

(OUTPUT / "protocol_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FUSION PROTOCOL =====")
print(json.dumps(summary, indent=2))

