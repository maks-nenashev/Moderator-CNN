"""
HAF-E01: External validation of frozen DINOv2.

Dataset: HAF 2024
DOI: 10.5281/zenodo.17389614
License: CC BY 4.0

Protocol:
    - 11 identities
    - 22 videos
    - 88 images
    - 1936 cross-video comparisons
    - No training or threshold optimization
"""

import csv
import json
import time
import hashlib
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import torch
import numpy as np
from PIL import Image

from sklearn.metrics import roc_auc_score, roc_curve

from app.services.horse_vector_service import HorseVectorService


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = (
    Path.home()
    / "Downloads/equine_datasets/haf2024/evaluation_v1"
)

OUTPUT = Path("runs/haf2024/dino_v1")

assert not OUTPUT.exists(), f"Output already exists: {OUTPUT}"

torch.set_num_threads(8)

# Preserve the existing local Torch Hub cache.
torch.hub.set_dir(str(Path("weights/hub").resolve()))


def blocked_download(*args, **kwargs):
    raise RuntimeError("External model downloads are disabled.")


torch.hub.download_url_to_file = blocked_download


# ============================================================
# DATASET MANIFEST
# ============================================================

with (ROOT / "manifest.csv").open(newline="") as f:
    manifest = list(csv.DictReader(f))

with (ROOT / "pairs.csv").open(newline="") as f:
    pairs = list(csv.DictReader(f))

assert len(manifest) == 88
assert len(pairs) == 1936

records = {m["path"]: m for m in manifest}

assert len(records) == 88

print("\n===== HAF-E01 FROZEN DINOv2 =====")
print("Device:", "CPU")
print("Threads:", torch.get_num_threads())
print("Images:", len(manifest))
print("Pairs:", len(pairs))


# ============================================================
# MODEL INITIALIZATION
# ============================================================

started = time.perf_counter()
service = HorseVectorService()
init_time = time.perf_counter() - started

print(f"Model initialization: {init_time:.3f}s")


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

embeddings = {}
latencies = []

for i, record in enumerate(manifest, start=1):

    path = ROOT / record["path"]

    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    assert actual_hash == record["sha256"], (
        f"Image integrity error: {path}"
    )

    with Image.open(path) as source:
        image = source.convert("RGB")

    started = time.perf_counter()

    with torch.inference_mode():
        vector = service.extract_embedding(image)

    elapsed = (time.perf_counter() - started) * 1000

    vector = np.asarray(vector, dtype=np.float64).reshape(-1)

    assert np.isfinite(vector).all()
    assert np.linalg.norm(vector) > 0

    vector /= np.linalg.norm(vector)

    embeddings[record["path"]] = vector
    latencies.append(elapsed)

    print(
        f"[{i:02d}/{len(manifest)}] "
        f"ID={record['horse_id']:>2s} "
        f"split={record['split']:7s} "
        f"dim={len(vector)} "
        f"time={elapsed:.2f}ms"
    )


# ============================================================
# PAIRWISE VERIFICATION
# ============================================================

results = []

for pair in pairs:

    q = pair["query_path"]
    g = pair["gallery_path"]

    similarity = float(np.dot(embeddings[q], embeddings[g]))
    similarity = float(np.clip(similarity, -1.0, 1.0))

    results.append({
        **pair,
        "query_condition": records[q]["condition"],
        "gallery_condition": records[g]["condition"],
        "score": similarity
    })


# ============================================================
# VERIFICATION METRICS
# ============================================================

def verification_metrics(rows):

    y = np.array([int(r["label"]) for r in rows])
    scores = np.array([float(r["score"]) for r in rows])

    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    fnr = 1.0 - tpr

    index = np.argmin(np.abs(fpr - fnr))

    def tar_at_far(target):
        valid = tpr[fpr <= target]
        return float(np.max(valid)) if len(valid) else 0.0

    return {
        "pairs": len(rows),
        "genuine_pairs": int(np.sum(y == 1)),
        "impostor_pairs": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "eer_approx": float((fpr[index] + fnr[index]) / 2),
        "tar_at_far_1pct": tar_at_far(0.01),
        "genuine_mean": float(scores[y == 1].mean()),
        "impostor_mean": float(scores[y == 0].mean())
    }


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def retrieval_metrics(rows):

    queries = defaultdict(list)

    for row in rows:
        queries[row["query_path"]].append(row)

    ranks = []
    average_precisions = []

    for candidates in queries.values():

        ranked = sorted(
            candidates,
            key=lambda r: (-float(r["score"]), r["gallery_path"])
        )

        correct = np.array(
            [int(r["label"]) for r in ranked]
        )

        # Image-level average precision
        precision = np.cumsum(correct) / np.arange(
            1, len(correct) + 1
        )

        average_precisions.append(
            float(np.sum(precision * correct) / np.sum(correct))
        )

        # Identity-level retrieval:
        # maximum similarity across gallery images
        identity_scores = {}

        for item in ranked:

            hid = item["gallery_id"]
            score = float(item["score"])

            identity_scores[hid] = max(
                identity_scores.get(hid, -np.inf),
                score
            )

        ordered_ids = sorted(
            identity_scores,
            key=lambda hid: (-identity_scores[hid], hid)
        )

        true_id = ranked[0]["query_id"]

        ranks.append(ordered_ids.index(true_id) + 1)

    ranks = np.array(ranks)

    return {
        "queries": len(ranks),
        "rank_1": float(np.mean(ranks <= 1)),
        "rank_5": float(np.mean(ranks <= 5)),
        "image_map": float(np.mean(average_precisions)),
        "mean_identity_rank": float(np.mean(ranks))
    }


# ============================================================
# FULL COHORT AND CROSS-CONDITION SUBSET
# ============================================================

cross_condition = [
    r for r in results
    if int(r["query_id"]) <= 9
    and int(r["gallery_id"]) <= 9
    and r["query_condition"] != r["gallery_condition"]
]

metrics = {
    "experiment": "HAF-E01",
    "dataset": "HAF 2024",
    "doi": "10.5281/zenodo.17389614",
    "protocol": "evaluation_v1",
    "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "service_sha256": hashlib.sha256(
        Path("app/services/horse_vector_service.py").read_bytes()
    ).hexdigest(),
    "torch_version": torch.__version__,
    "embedding_dimension": len(next(iter(embeddings.values()))),
    "model_initialization_seconds": init_time,
    "latency_mean_ms": float(np.mean(latencies)),
    "latency_median_ms": float(np.median(latencies)),
    "latency_p95_ms": float(np.percentile(latencies, 95)),
    "full_cohort": {
        **verification_metrics(results),
        **retrieval_metrics(results)
    },
    "cross_condition_subset": {
        **verification_metrics(cross_condition),
        **retrieval_metrics(cross_condition)
    }
}


# ============================================================
# SAVE REPRODUCIBLE RESULTS
# ============================================================

OUTPUT.mkdir(parents=True)

with (OUTPUT / "pair_scores.csv").open("w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

np.savez_compressed(
    OUTPUT / "embeddings.npz",
    paths=np.array(list(embeddings)),
    embeddings=np.stack(list(embeddings.values()))
)

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== FINAL METRICS =====")
print(json.dumps(metrics, indent=2))

print("\n===== HAF-E01 COMPLETE =====")
print("Output:", OUTPUT)

