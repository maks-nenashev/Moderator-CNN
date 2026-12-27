"""
Equine V5 — geometric feature extraction for score fusion.

Production LoFTR + H-RANSAC.
Frozen pair protocol.
Local checkpoint.
Resumable execution.
"""

import csv
import json
import time
import hashlib
import inspect
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import torch
from PIL import Image
from kornia.feature import LoFTR

from app.services.horse_biometrics_service import (
    HorseBiometricsService
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("runs/equine_v5/development_v1")
OUTPUT = Path("runs/equine_v5/fusion_features_v1")

PROTOCOL = OUTPUT / "pair_protocol.csv"
CACHE = OUTPUT / "pair_features.csv"
CONFIG = OUTPUT / "feature_config.json"

WEIGHTS = Path("weights/checkpoints/loftr_outdoor.ckpt")

torch.set_num_threads(8)

assert PROTOCOL.is_file()
assert WEIGHTS.is_file()


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


config = {
    "experiment": "EQUINE-V5-FUSION-FEATURES",
    "protocol_sha256": sha256(PROTOCOL),
    "checkpoint_sha256": sha256(WEIGHTS),
    "manifest_sha256": sha256(ROOT / "manifest.csv"),
    "service_sha256": sha256(
        Path("app/services/horse_biometrics_service.py")
    ),
    "device": "cpu",
    "threads": 8,
    "input_resolution": [384, 384],
    "confidence_threshold": 0.25,
    "estimator": "H_RANSAC",
    "reprojection_threshold": 3.0
}

if CONFIG.exists():

    assert json.loads(CONFIG.read_text()) == config, (
        "Configuration changed. Do not mix experiments."
    )

else:
    CONFIG.write_text(json.dumps(config, indent=2))


# ============================================================
# FIXED PAIR PROTOCOL
# ============================================================

with PROTOCOL.open(newline="") as f:
    pairs = list(csv.DictReader(f))

assert len(pairs) == 1716

with (ROOT / "manifest.csv").open(newline="") as f:

    manifest = {
        row["crop_path"]: row
        for row in csv.DictReader(f)
        if row["status"] == "OK"
    }

required_paths = {
    row[key]
    for row in pairs
    for key in ["image_a", "image_b"]
}

images = {}

for filename in sorted(required_paths):

    path = Path(filename)

    assert sha256(path) == manifest[filename]["crop_sha256"]

    with Image.open(path) as source:
        images[filename] = source.convert("RGB")

print("Loaded crops:", len(images))


# ============================================================
# RESUME CACHE
# ============================================================

completed = {}

if CACHE.exists():

    with CACHE.open(newline="") as f:

        for row in csv.DictReader(f):

            idx = int(row["pair_idx"])

            assert idx not in completed
            assert row["inliers_count"] != ""

            completed[idx] = row

expected = {
    int(row["pair_idx"]): row for row in pairs
}

for idx, row in completed.items():

    assert idx in expected

    for key in expected[idx]:
        assert row[key] == expected[idx][key]

print("\n===== FUSION FEATURE EXTRACTION =====")
print("Total pairs:", len(pairs))
print("Completed:", len(completed))
print("Remaining:", len(pairs) - len(completed))


# ============================================================
# OFFLINE MODEL LOADING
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

assert loader_calls, "Local checkpoint was not loaded."

print("LoFTR initialized: OK")


# ============================================================
# GEOMETRIC FEATURE EXTRACTION
# ============================================================

fields = list(pairs[0].keys()) + [
    "inliers_count",
    "log_inliers",
    "latency_ms"
]

new_file = not CACHE.exists() or CACHE.stat().st_size == 0

started = time.perf_counter()
processed = 0

with CACHE.open("a", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)

    if new_file:
        writer.writeheader()

    for pair in pairs:

        idx = int(pair["pair_idx"])

        if idx in completed:
            continue

        image_a = images[pair["image_a"]]
        image_b = images[pair["image_b"]]

        t0 = time.perf_counter()

        result = service.compare_crops(
            image_a, image_b
        )

        latency = (
            time.perf_counter() - t0
        ) * 1000

        inliers = int(result["inliers_count"])

        import math

        row = {
            **pair,
            "inliers_count": inliers,
            "log_inliers": math.log1p(inliers),
            "latency_ms": round(latency, 3)
        }

        writer.writerow(row)
        f.flush()

        completed[idx] = row
        processed += 1

        if processed == 1 or processed % 10 == 0:

            elapsed = time.perf_counter() - started
            remaining = len(pairs) - len(completed)

            eta = remaining * elapsed / processed / 60

            print(
                f"[{len(completed):04d}/{len(pairs)}] "
                f"split={pair['split']:10s} "
                f"label={pair['label']} "
                f"inliers={inliers:3d} "
                f"time={latency:.0f}ms "
                f"ETA={eta:.1f}min",
                flush=True
            )


# ============================================================
# FINAL AUDIT
# ============================================================

assert len(completed) == len(pairs)

from collections import Counter

counts = Counter(
    f"{r['split']}_label_{r['label']}"
    for r in completed.values()
)

summary = {
    "complete": True,
    "pairs": len(completed),
    "distribution": dict(counts),
    "features": [
        "dino_score",
        "inliers_count",
        "log_inliers"
    ],
    "features_sha256": sha256(CACHE)
}

(OUTPUT / "feature_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FUSION FEATURES COMPLETE =====")
print(json.dumps(summary, indent=2))

