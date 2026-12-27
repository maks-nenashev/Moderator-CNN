"""
HAF-E02: External evaluation of production LoFTR + RANSAC.

Dataset: HAF 2024
DOI: 10.5281/zenodo.17389614

Fixed protocol:
    88 images
    1936 cross-video pairs
    Existing production preprocessing
    Local checkpoint
    Resumable pair evaluation
"""

import csv
import json
import time
import hashlib
import inspect
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from collections import Counter

import torch
import cv2
import numpy as np
from PIL import Image
from kornia.feature import LoFTR
from sklearn.metrics import roc_auc_score, roc_curve

from app.services.horse_biometrics_service import (
    HorseBiometricsService
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = (
    Path.home()
    / "Downloads/equine_datasets/haf2024/evaluation_v1"
)

WEIGHTS = Path("weights/checkpoints/loftr_outdoor.ckpt")
OUTPUT = Path("runs/haf2024/loftr_v1")

OUTPUT.mkdir(parents=True, exist_ok=True)

CACHE = OUTPUT / "pair_scores.csv"
CONFIG = OUTPUT / "config.json"

torch.set_num_threads(8)

assert WEIGHTS.is_file(), f"Checkpoint missing: {WEIGHTS}"


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


config = {
    "experiment": "HAF-E02",
    "checkpoint_sha256": sha256(WEIGHTS),
    "manifest_sha256": sha256(ROOT / "manifest.csv"),
    "protocol_sha256": sha256(ROOT / "pairs.csv"),
    "service_sha256": sha256(
        Path("app/services/horse_biometrics_service.py")
    ),
    "device": "cpu",
    "threads": 8,
    "input_resolution": [384, 384],
    "confidence_threshold": 0.25,
    "estimator": "H_RANSAC",
    "reprojection_threshold": 3.0,
    "standalone_threshold": 15,
    "cascade_threshold": 14
}

if CONFIG.exists():

    previous = json.loads(CONFIG.read_text())

    assert previous == config, (
        "Configuration changed. Do not mix experiments."
    )

else:
    CONFIG.write_text(json.dumps(config, indent=2))


# ============================================================
# DATASET AND PROTOCOL
# ============================================================

with (ROOT / "manifest.csv").open(newline="") as f:
    manifest = list(csv.DictReader(f))

with (ROOT / "pairs.csv").open(newline="") as f:
    pairs = list(csv.DictReader(f))

assert len(manifest) == 88
assert len(pairs) == 1936

images = {}
records = {}

for record in manifest:

    path = ROOT / record["path"]

    assert sha256(path) == record["sha256"]

    with Image.open(path) as source:
        images[record["path"]] = source.convert("RGB")

    records[record["path"]] = record


# ============================================================
# LOAD EXISTING CACHE
# ============================================================

completed = {}

if CACHE.exists():

    with CACHE.open(newline="") as f:

        for row in csv.DictReader(f):

            key = (row["query_path"], row["gallery_path"])

            assert key not in completed, "Duplicate cached pair"
            assert row["inliers_count"] != "", "Incomplete row"

            completed[key] = row

expected = {
    (p["query_path"], p["gallery_path"])
    for p in pairs
}

assert set(completed).issubset(expected)

print("\n===== HAF-E02 =====")
print("Local checkpoint:", WEIGHTS)
print("Checkpoint SHA256:", config["checkpoint_sha256"])
print("Total pairs:", len(pairs))
print("Cached pairs:", len(completed))
print("Remaining:", len(pairs) - len(completed))


# ============================================================
# OFFLINE PRODUCTION MODEL INITIALIZATION
# ============================================================

loader_calls = []


def local_loader(*args, **kwargs):

    loader_calls.append(True)

    return torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True
    )


def blocked_download(*args, **kwargs):
    raise RuntimeError("External downloads are disabled.")


module = inspect.getmodule(LoFTR)

with ExitStack() as stack:

    stack.enter_context(
        patch.object(
            torch.hub,
            "load_state_dict_from_url",
            side_effect=local_loader
        )
    )

    stack.enter_context(
        patch.object(
            torch.hub,
            "download_url_to_file",
            side_effect=blocked_download
        )
    )

    if hasattr(module, "load_state_dict_from_url"):

        stack.enter_context(
            patch.object(
                module,
                "load_state_dict_from_url",
                side_effect=local_loader
            )
        )

    service = HorseBiometricsService(match_threshold=15)

assert loader_calls, "Local checkpoint loader was not used."

print("Production LoFTR initialized: OK")


# ============================================================
# RESUMABLE PAIR EVALUATION
# ============================================================

fields = [
    "query_path",
    "gallery_path",
    "query_id",
    "gallery_id",
    "label",
    "query_condition",
    "gallery_condition",
    "inliers_count",
    "status",
    "latency_ms"
]

new_file = not CACHE.exists()

started = time.perf_counter()
processed = 0

with CACHE.open("a", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)

    if new_file:
        writer.writeheader()

    for pair in pairs:

        q = pair["query_path"]
        g = pair["gallery_path"]

        key = (q, g)

        if key in completed:
            continue

        t0 = time.perf_counter()

        result = service.compare_crops(
            images[q], images[g]
        )

        latency = (time.perf_counter() - t0) * 1000

        row = {
            **pair,
            "query_condition": records[q]["condition"],
            "gallery_condition": records[g]["condition"],
            "inliers_count": int(result["inliers_count"]),
            "status": result["status"],
            "latency_ms": round(latency, 3)
        }

        writer.writerow(row)
        f.flush()

        completed[key] = row
        processed += 1

        if processed == 1 or processed % 10 == 0:

            elapsed = time.perf_counter() - started
            remaining = len(pairs) - len(completed)

            eta = remaining * elapsed / processed / 60

            print(
                f"[{len(completed):04d}/{len(pairs)}] "
                f"inliers={row['inliers_count']:3d} "
                f"label={row['label']} "
                f"time={latency:.0f}ms "
                f"ETA={eta:.1f}min",
                flush=True
            )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(rows):

    y = np.array([int(r["label"]) for r in rows])
    scores = np.array([int(r["inliers_count"]) for r in rows])

    fpr, tpr, _ = roc_curve(
        y, scores, drop_intermediate=False
    )

    fnr = 1.0 - tpr

    index = np.argmin(np.abs(fpr - fnr))

    metrics = {
        "pairs": len(rows),
        "genuine_pairs": int(np.sum(y == 1)),
        "impostor_pairs": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "eer_approx": float((fpr[index] + fnr[index]) / 2),
        "tar_at_far_1pct": float(np.max(tpr[fpr <= 0.01])),
        "genuine_mean": float(scores[y == 1].mean()),
        "impostor_mean": float(scores[y == 0].mean()),
        "genuine_max": int(scores[y == 1].max()),
        "impostor_max": int(scores[y == 0].max())
    }

    for threshold in [14, 15]:

        accepted = scores >= threshold

        metrics[f"threshold_{threshold}"] = {
            "tar": float(np.mean(accepted[y == 1])),
            "far": float(np.mean(accepted[y == 0])),
            "frr": float(np.mean(~accepted[y == 1])),
            "true_accepts": int(np.sum(accepted & (y == 1))),
            "false_accepts": int(np.sum(accepted & (y == 0)))
        }

    return metrics


rows = list(completed.values())

assert len(rows) == 1936

cross_condition = [
    r for r in rows
    if int(r["query_id"]) <= 9
    and int(r["gallery_id"]) <= 9
    and r["query_condition"] != r["gallery_condition"]
]

latencies = np.array(
    [float(r["latency_ms"]) for r in rows]
)

metrics = {
    **config,
    "latency_mean_ms": float(latencies.mean()),
    "latency_median_ms": float(np.median(latencies)),
    "latency_p95_ms": float(np.percentile(latencies, 95)),
    "full_cohort": calculate_metrics(rows),
    "cross_condition_subset": calculate_metrics(cross_condition)
}

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== FINAL METRICS =====")
print(json.dumps(metrics, indent=2))

print("\n===== HAF-E02 COMPLETE =====")
print("Output:", OUTPUT)

