"""
Equine V5 — Development dataset preparation.

Source:
    OLX Poland / Ukraine, listing-derived identities.

Known detector-source overlaps:
    IDs 1 and 2, excluded entirely.

Models:
    Existing YOLOv8 horse head detector.
    Existing frozen HorseVectorService (DINOv2).

No training in this stage.
"""

import csv
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.services.horse_vector_service import HorseVectorService


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("datasets/horse/reid")

OUTPUT = Path("runs/equine_v5/development_v1")

DETECTOR = Path("models/horse/yolov8_horse_head.pt")

EXCLUDED_IDS = {"1", "2"}

SEED = 42
DET_CONF = 0.50

EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

torch.set_num_threads(8)
torch.hub.set_dir(str(Path("weights/hub").resolve()))


def blocked_download(*args, **kwargs):
    raise RuntimeError("External model downloads are disabled.")


torch.hub.download_url_to_file = blocked_download

assert ROOT.is_dir()
assert DETECTOR.is_file()
assert not OUTPUT.exists(), "Development V1 already exists."


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


# ============================================================
# IDENTITY-DISJOINT SPLIT
# ============================================================

all_ids = sorted(
    [
        p.name for p in ROOT.iterdir()
        if p.is_dir() and p.name not in EXCLUDED_IDS
    ],
    key=int
)

assert len(all_ids) == 41

rng = np.random.default_rng(SEED)

ids = rng.permutation(all_ids).tolist()

splits = {
    "train": ids[:25],
    "validation": ids[25:33],
    "test": ids[33:]
}

assert not set(splits["train"]) & set(splits["validation"])
assert not set(splits["train"]) & set(splits["test"])
assert not set(splits["validation"]) & set(splits["test"])

split_by_id = {
    hid: split
    for split, group in splits.items()
    for hid in group
}

OUTPUT.mkdir(parents=True)

(OUTPUT / "identity_splits.json").write_text(
    json.dumps(splits, indent=2)
)

print("\n===== IDENTITY SPLITS =====")
print(json.dumps(splits, indent=2))


# ============================================================
# MODELS
# ============================================================

detector = YOLO(str(DETECTOR))
vector_service = HorseVectorService()

print("\nDetector SHA256:", sha256(DETECTOR))


# ============================================================
# DETECTION AND EMBEDDING
# ============================================================

records = []
vectors = []
vector_paths = []
vector_ids = []
vector_splits = []

total = 0

for hid in all_ids:

    total += sum(
        1 for p in (ROOT / hid).iterdir()
        if p.is_file() and p.suffix.lower() in EXT
    )

assert total == 184

processed = 0

for hid in all_ids:

    split = split_by_id[hid]

    files = sorted(
        p for p in (ROOT / hid).iterdir()
        if p.is_file() and p.suffix.lower() in EXT
    )

    for path in files:

        processed += 1

        row = {
            "horse_id": hid,
            "split": split,
            "source_path": str(path),
            "source_sha256": sha256(path),
            "status": "",
            "det_conf": "",
            "bbox": "",
            "crop_path": "",
            "crop_sha256": "",
            "embedding_dim": "",
            "detector_ms": "",
            "embedding_ms": ""
        }

        with Image.open(path) as source:
            image = source.convert("RGB")

        started = time.perf_counter()

        result = detector(
            image,
            conf=DET_CONF,
            device="cpu",
            verbose=False
        )

        row["detector_ms"] = round(
            (time.perf_counter() - started) * 1000, 3
        )

        if not result or len(result[0].boxes) == 0:

            row["status"] = "NO_DETECTION"
            records.append(row)

            print(
                f"[{processed}/{total}] "
                f"ID={hid} NO_DETECTION"
            )

            continue

        boxes = result[0].boxes
        index = int(boxes.conf.argmax().item())
        box = boxes[index]

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        w, h = image.size

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:

            row["status"] = "INVALID_BOX"
            records.append(row)
            continue

        # Full detector ROI, without tight cropping or SAM.
        crop = image.crop((x1, y1, x2, y2))

        target_dir = OUTPUT / "crops" / split / hid
        target_dir.mkdir(parents=True, exist_ok=True)

        target = target_dir / (
            f"{path.stem}_{row['source_sha256'][:12]}.png"
        )

        crop.save(target)

        started = time.perf_counter()

        with torch.inference_mode():

            vector = vector_service.extract_embedding(crop)

        elapsed = (time.perf_counter() - started) * 1000

        vector = np.asarray(
            vector, dtype=np.float64
        ).reshape(-1)

        assert len(vector) == 384
        assert np.isfinite(vector).all()
        assert np.linalg.norm(vector) > 0

        vector /= np.linalg.norm(vector)

        vectors.append(vector)
        vector_paths.append(str(target))
        vector_ids.append(hid)
        vector_splits.append(split)

        row.update({
            "status": "OK",
            "det_conf": float(box.conf[0].item()),
            "bbox": json.dumps([x1, y1, x2, y2]),
            "crop_path": str(target),
            "crop_sha256": sha256(target),
            "embedding_dim": len(vector),
            "embedding_ms": round(elapsed, 3)
        })

        records.append(row)

        print(
            f"[{processed}/{total}] "
            f"{split:10s} ID={hid:>2s} "
            f"crop={crop.size} "
            f"dino={elapsed:.2f}ms"
        )


# ============================================================
# SAVE ARTIFACTS
# ============================================================

with (OUTPUT / "manifest.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)

np.savez_compressed(
    OUTPUT / "embeddings.npz",
    embeddings=np.stack(vectors),
    paths=np.array(vector_paths),
    horse_ids=np.array(vector_ids),
    splits=np.array(vector_splits)
)

counts = Counter(
    (r["split"], r["status"])
    for r in records
)

valid_per_id = Counter(vector_ids)

summary = {
    "seed": SEED,
    "excluded_ids": sorted(EXCLUDED_IDS),
    "source_identities": len(all_ids),
    "source_images": total,
    "valid_embeddings": len(vectors),
    "detector_confidence": DET_CONF,
    "detector_sha256": sha256(DETECTOR),
    "vector_service_sha256": sha256(
        Path("app/services/horse_vector_service.py")
    ),
    "crop_policy": "full_detector_roi",
    "status_counts": {
        f"{split}_{status}": count
        for (split, status), count in counts.items()
    },
    "valid_images_per_id": {
        hid: valid_per_id[hid]
        for hid in all_ids
    },
    "identities_with_fewer_than_two_valid_images": [
        hid for hid in all_ids if valid_per_id[hid] < 2
    ]
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== DEVELOPMENT DATASET SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\n===== PREPARATION COMPLETE =====")
print("Output:", OUTPUT)

