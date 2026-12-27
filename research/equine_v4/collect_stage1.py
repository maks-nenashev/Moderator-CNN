import os
import sys
import csv
import json
import time
import hashlib
import zipfile
import traceback
from pathlib import Path
from collections import Counter
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from app.services.horse_vector_service import HorseVectorService

torch.manual_seed(42)
torch.set_num_threads(8)

DATA = ROOT / "datasets/horse/reid"
MODEL = ROOT / "models/horse/yolov8_horse_head.pt"

OUT = (
    Path.home()
    / "MVA_research_audit"
    / datetime.now().strftime("equine_v4_%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

summary = {"complete": False}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def dataset_stats(rows):
    counts = Counter(r["id"] for r in rows)
    n = len(rows)
    pos = sum(v * (v - 1) // 2 for v in counts.values())
    total = n * (n - 1) // 2

    return {
        "images": n,
        "identities": len(counts),
        "genuine": pos,
        "impostor": total - pos,
        "total_pairs": total,
        "singletons": [
            k for k, v in counts.items() if v == 1
        ]
    }


def evaluate(vectors, rows):
    matrix = vectors.astype(np.float64) @ vectors.astype(np.float64).T
    ids = np.array([r["id"] for r in rows])

    i, j = np.triu_indices(len(rows), k=1)
    labels = ids[i] == ids[j]
    scores = matrix[i, j]

    pos = scores[labels]
    neg = np.sort(scores[~labels])

    auc = np.mean(
        (
            np.searchsorted(neg, pos, side="left")
            + np.searchsorted(neg, pos, side="right")
        ) / (2 * len(neg))
    )

    queries = []

    for q in range(len(rows)):
        ranking = np.argsort(-matrix[q], kind="stable")
        ranking = ranking[ranking != q]

        matches = np.flatnonzero(ids[ranking] == ids[q])

        if len(matches) == 0:
            continue

        queries.append({
            "query": q,
            "id": int(ids[q]),
            "rank": int(matches[0]) + 1,
            "top1": int(ranking[0])
        })

    ranks = np.array([r["rank"] for r in queries])

    metrics = {
        "auc": float(auc),
        "queries": len(ranks),
        "hit1": float(np.mean(ranks == 1)),
        "hit5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
        "mrr5": float(np.mean(
            np.where(ranks <= 5, 1.0 / ranks, 0)
        ))
    }

    return matrix, queries, metrics


try:
    print("===== STAGE 1: DATASET AUDIT =====", flush=True)

    files = sorted(
        p for p in DATA.glob("*/*")
        if p.is_file()
        and p.parent.name.isdigit()
        and p.suffix.lower() in EXTENSIONS
    )

    manifest = [
        {
            "path": p.relative_to(DATA).as_posix(),
            "id": int(p.parent.name),
            "sha256": sha256(p)
        }
        for p in files
    ]

    save_csv(OUT / "manifest.csv", manifest)

    manifest_text = "\n".join(sorted(
        r["sha256"] + "  " + r["path"]
        for r in manifest
    ))

    manifest_hash = hashlib.sha256(
        manifest_text.encode()
    ).hexdigest()

    summary["dataset_sha256"] = manifest_hash
    summary["detector_sha256"] = sha256(MODEL)
    summary["raw_dataset"] = dataset_stats(manifest)

    print(summary["raw_dataset"], flush=True)
    print("Dataset SHA256:", manifest_hash, flush=True)

    print("\n===== STAGE 2: YOLO DETECTION =====", flush=True)

    detector = YOLO(str(MODEL))

    detected = []
    audit = []

    for number, row in enumerate(manifest, 1):

        if row["id"] in (1, 2):
            continue

        path = DATA / row["path"]

        with Image.open(path) as source:
            image = source.convert("RGB")

        started = time.perf_counter()

        result = detector.predict(
            image,
            conf=0.35,
            imgsz=640,
            device="cpu",
            verbose=False,
            save=False
        )[0]

        latency = (
            time.perf_counter() - started
        ) * 1000

        boxes = result.boxes

        confidence = 0.0
        bbox = None

        if boxes is not None and len(boxes):
            best = int(boxes.conf.argmax())
            confidence = float(boxes.conf[best])

            x1, y1, x2, y2 = map(
                int, boxes.xyxy[best].tolist()
            )

            bbox = [
                max(0, x1),
                max(0, y1),
                min(image.width, x2),
                min(image.height, y2)
            ]

        record = {
            **row,
            "confidence": confidence,
            "bbox": bbox,
            "detector_ms": latency
        }

        audit.append(record)

        if bbox is not None:
            detected.append(record)

        print(
            f"{number}/{len(manifest)} "
            f"{row['path']} conf={confidence:.4f}",
            flush=True
        )

    save_csv(OUT / "detections.csv", audit)

    accepted = [
        r for r in detected
        if r["confidence"] >= 0.50
    ]

    summary["conf035"] = dataset_stats(detected)
    summary["conf050"] = dataset_stats(accepted)

    print("\nCONF 0.35:", summary["conf035"])
    print("CONF 0.50:", summary["conf050"])

    save_csv(
        OUT / "matrix_index.csv",
        [
            {"index": i, **r}
            for i, r in enumerate(accepted)
        ]
    )

    del detector

    print("\n===== STAGE 3: DINOv2 =====", flush=True)

    service = HorseVectorService()
    service.model.eval()

    summary["transform"] = str(service.transform)

    for variant, margin in [
        ("full", 0.0),
        ("tight", 0.15)
    ]:
        vectors = []
        timings = []

        print("\nVARIANT:", variant, flush=True)

        for i, row in enumerate(accepted, 1):

            with Image.open(DATA / row["path"]) as source:
                image = source.convert("RGB")

            x1, y1, x2, y2 = row["bbox"]

            dx = (x2 - x1) * margin
            dy = (y2 - y1) * margin

            crop = image.crop((
                int(x1 + dx),
                int(y1 + dy),
                int(x2 - dx),
                int(y2 - dy)
            ))

            if i == 1:
                service.extract_embedding(crop)

            started = time.perf_counter()

            vector = np.asarray(
                service.extract_embedding(crop),
                dtype=np.float32
            ).reshape(-1)

            timings.append(
                (time.perf_counter() - started) * 1000
            )

            assert vector.shape == (384,)
            assert np.isfinite(vector).all()
            assert abs(np.linalg.norm(vector) - 1) < 0.001

            vectors.append(vector)

            if i % 20 == 0:
                print(
                    f"{variant}: {i}/{len(accepted)}",
                    flush=True
                )

        vectors = np.stack(vectors)

        matrix, queries, metrics = evaluate(
            vectors, accepted
        )

        metrics["latency_p50_ms"] = float(
            np.median(timings)
        )

        np.save(OUT / f"{variant}_vectors.npy", vectors)
        np.save(OUT / f"{variant}_scores.npy", matrix)
        np.save(
            OUT / f"{variant}_times_ms.npy",
            np.array(timings)
        )

        save_csv(
            OUT / f"{variant}_queries.csv",
            queries
        )

        summary[variant] = metrics

        print(
            json.dumps(metrics, indent=2),
            flush=True
        )

    summary["complete"] = True

except Exception:
    summary["error"] = traceback.format_exc()
    print(summary["error"], flush=True)

finally:
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    archive = OUT.with_suffix(".zip")

    with zipfile.ZipFile(
        archive, "x", zipfile.ZIP_DEFLATED
    ) as z:
        for path in OUT.iterdir():
            if path.is_file():
                z.write(path, path.name)

        z.write(
            Path(__file__).resolve(),
            "collect_stage1.py"
        )

    print("\n===== RESULT =====")
    print(json.dumps(summary, indent=2))
    print("ARCHIVE:", archive)

sys.exit(0 if summary["complete"] else 1)
