"""
FindWay — Equine M01 end-to-end numerical regression.

Read-only validation against archived development artifacts.
No training, deployment, or gallery modifications.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from ultralytics import YOLO

from app.core.model_registry import ModelRegistry
from app.services.horse_vector_service import HorseVectorService

from app.services.horse_retrieval_service import (
    HorseRetrievalService,
    FROZEN_NAMESPACE,
    ADAPTED_NAMESPACE,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("datasets/horse/reid")
AUDIT = Path("runs/equine_v5/development_v1")

DETECTOR = Path("models/horse/yolov8_horse_head.pt")

DETECTOR_SHA256 = (
    "3f9276d8fb8576ff69416874affa3d7aac"
    "e327a8565c27073b54851ca10fb639"
)

DINO_SHA256 = (
    "b938bf1bc15cd2ec0feacfe3a1bb553fe"
    "8ea9ca46a7e1d8d00217f29aef60cd9"
)

EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp"
}

ATOL = 2e-6


# ============================================================
# ARTIFACT INTEGRITY
# ============================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def blocked_download(*args, **kwargs):

    raise RuntimeError(
        "Remote checkpoint downloads are disabled"
    )


# ============================================================
# SOURCE IMAGE INDEX
# ============================================================

def build_source_index():

    index = {}

    for path in sorted(ROOT.rglob("*")):

        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):
            index[sha256(path)] = path

    return index


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=12,
        help="Number of images; 0 means all retained images",
    )

    args = parser.parse_args()

    assert args.limit >= 0

    torch.set_num_threads(8)

    torch.hub.set_dir(
        str(Path("weights/hub").resolve())
    )

    # Block PyTorch checkpoint downloads in this audit process.
    torch.hub.download_url_to_file = blocked_download
    torch.hub.load_state_dict_from_url = blocked_download

    assert sha256(DETECTOR) == DETECTOR_SHA256

    # Resolve the canonical legacy loader weight path.
    dino_path = next(
        path for path in [
            Path(
                "/app/weights/checkpoints/"
                "dinov2_vits14_pretrain.pth"
            ),
            Path(
                "weights/checkpoints/"
                "dinov2_vits14_pretrain.pth"
            ),
        ]
        if path.is_file()
    )

    assert sha256(dino_path) == DINO_SHA256

    print("[PASS] YOLO and DINOv2 checkpoint integrity")

    # ========================================================
    # LOAD RESEARCH REFERENCES
    # ========================================================

    with (AUDIT / "manifest.csv").open() as file:

        rows = [
            row for row in csv.DictReader(file)
            if row["status"] == "OK"
        ]

    with np.load(
        AUDIT / "embeddings.npz",
        allow_pickle=False,
    ) as data:

        paths = data["paths"]
        vectors = data["embeddings"]

        assert vectors.shape == (167, 384)

        reference = {
            str(Path(path)): vector
            for path, vector in zip(paths, vectors)
        }

    assert len(rows) == 167
    assert len(reference) == 167

    print(f"[PASS] Reference embeddings: {len(reference)}")

    source_index = build_source_index()

    if args.limit:
        rows = rows[:args.limit]

    # ========================================================
    # INITIALIZE REAL MODELS
    # ========================================================

    detector = YOLO(str(DETECTOR))

    vector_service = HorseVectorService()

    assert str(vector_service.device) == "cpu"

    adapter = ModelRegistry.get_equine_metric_adapter()

    service = HorseRetrievalService(
        detector=detector,
        embedder=vector_service.extract_embedding,
        adapter=adapter,
    )

    print("[PASS] Real inference pipeline initialized")

    frozen_errors = []
    adapted_errors = []
    inference_times = []

    # ========================================================
    # NUMERICAL REGRESSION
    # ========================================================

    for index, row in enumerate(rows, start=1):

        source = source_index[row["source_sha256"]]

        crop_path = Path(row["crop_path"])

        assert sha256(crop_path) == row["crop_sha256"]

        with Image.open(source) as raw:
            image = raw.convert("RGB")

        started = time.perf_counter()

        result = service.extract(image)

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        assert result.status == "success"

        expected_bbox = tuple(
            json.loads(row["bbox"])
        )

        assert result.bbox == expected_bbox, (
            source,
            result.bbox,
            expected_bbox,
        )

        # Pixel-level equality against archived crop.
        with Image.open(crop_path) as saved:

            np.testing.assert_array_equal(
                np.asarray(image.crop(result.bbox)),
                np.asarray(saved.convert("RGB")),
            )

        expected_frozen = reference[
            str(crop_path)
        ]

        actual_frozen = result.embeddings[
            FROZEN_NAMESPACE
        ].astype(np.float64)

        # Match research float64 normalization.
        actual_frozen /= np.linalg.norm(actual_frozen)

        np.testing.assert_allclose(
            actual_frozen,
            expected_frozen,
            atol=ATOL,
            rtol=0,
        )

        # Reference adaptation of the archived frozen vector.
        expected_adapted = adapter.adapt_embedding(
            expected_frozen.astype(np.float32)
        )

        actual_adapted = result.embeddings[
            ADAPTED_NAMESPACE
        ]

        np.testing.assert_allclose(
            actual_adapted,
            expected_adapted,
            atol=ATOL,
            rtol=0,
        )

        frozen_error = float(np.max(np.abs(
            actual_frozen - expected_frozen
        )))

        adapted_error = float(np.max(np.abs(
            actual_adapted - expected_adapted
        )))

        frozen_errors.append(frozen_error)
        adapted_errors.append(adapted_error)
        inference_times.append(elapsed_ms)

        print(
            f"[{index}/{len(rows)}] PASS | "
            f"frozen_error={frozen_error:.3e} | "
            f"adapted_error={adapted_error:.3e} | "
            f"latency={elapsed_ms:.2f} ms"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("EQUINE M01 END-TO-END REGRESSION")
    print("=" * 65)

    print(f"Images verified: {len(rows)}")
    print(f"Frozen max error: {max(frozen_errors):.12e}")
    print(f"Adapted max error: {max(adapted_errors):.12e}")

    print(
        f"Mean latency: "
        f"{np.mean(inference_times):.2f} ms"
    )

    print(
        f"P95 latency: "
        f"{np.percentile(inference_times, 95):.2f} ms"
    )

    print("END-TO-END REGRESSION: PASS")


if __name__ == "__main__":
    main()
