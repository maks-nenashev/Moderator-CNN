"""
FindWay — Equine Model Provenance.

Deterministic model signatures and local artifact verification.
"""

import hashlib
import json
import os

from pathlib import Path

from app.services.horse_metric_adapter import (
    DEFAULT_CHECKPOINT,
    EXPECTED_SHA256 as ADAPTER_SHA256,
)

from app.services.horse_retrieval_service import (
    FROZEN_NAMESPACE,
    ADAPTED_NAMESPACE,
    ROI_POLICY,
)


BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_FLAG = "FINDWAY_EQUINE_M01_ENABLED"

DETECTOR_SHA256 = (
    "3f9276d8fb8576ff69416874affa3d7aac"
    "e327a8565c27073b54851ca10fb639"
)

BACKBONE_SHA256 = (
    "b938bf1bc15cd2ec0feacfe3a1bb553fe"
    "8ea9ca46a7e1d8d00217f29aef60cd9"
)

SOURCE_SHA256 = (
    "14c1704537e1929221e80b0fa1f52a36c"
    "1eda4c6495356cede62c0124d9715a9"
)


# ============================================================
# DOMAIN ERROR
# ============================================================

class HorseModelProfileError(RuntimeError):
    """Equine model profile verification failed."""


# ============================================================
# FEATURE FLAG
# ============================================================

def is_m01_enabled():

    return os.getenv(FEATURE_FLAG, "0") == "1"


# ============================================================
# FEATURE SPACE CONTRACTS
# ============================================================

FROZEN_PROFILE = {
    "namespace": FROZEN_NAMESPACE,
    "detector_sha256": DETECTOR_SHA256,
    "detector_confidence": 0.50,
    "roi_policy": ROI_POLICY,
    "backbone": "dinov2_vits14",
    "backbone_sha256": BACKBONE_SHA256,
    "source_sha256": SOURCE_SHA256,
    "color_space": "RGB",
    "resize": [224, 224],
    "preprocessing": "horse-vector-imagenet-v1",
    "dimension": 384,
    "dtype": "float32",
    "normalization": "l2",
}

ADAPTED_PROFILE = {
    **FROZEN_PROFILE,
    "namespace": ADAPTED_NAMESPACE,
    "adapter_sha256": ADAPTER_SHA256,
    "adapter_architecture": "384-32-384-residual-gelu",
    "adapter_alpha": 0.25,
}


# ============================================================
# DETERMINISTIC MODEL SIGNATURES
# ============================================================

def profile_signature(profile):

    payload = json.dumps(
        profile,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


MODEL_SIGNATURES = {
    FROZEN_NAMESPACE: profile_signature(
        FROZEN_PROFILE
    ),
    ADAPTED_NAMESPACE: profile_signature(
        ADAPTED_PROFILE
    ),
}


# ============================================================
# ARTIFACT VERIFICATION
# ============================================================

def verify_file(path, expected_sha256):

    path = Path(path)

    if not path.is_file():
        raise HorseModelProfileError(
            f"Missing artifact: {path.name}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    if digest.hexdigest() != expected_sha256:
        raise HorseModelProfileError(
            f"Artifact mismatch: {path.name}"
        )


def verify_dino_source(root):

    root = Path(root)

    if not (root / "dinov2").is_dir():
        raise HorseModelProfileError(
            "Local DINOv2 source unavailable"
        )

    files = sorted(
        (root / "dinov2").rglob("*.py")
    )

    hubconf = root / "hubconf.py"

    if not hubconf.is_file():
        raise HorseModelProfileError(
            "Local DINOv2 hubconf unavailable"
        )

    files.append(hubconf)

    digest = hashlib.sha256()

    for file in files:

        digest.update(
            str(file.relative_to(root)).encode()
        )

        digest.update(b"\0")
        digest.update(file.read_bytes())

    if digest.hexdigest() != SOURCE_SHA256:
        raise HorseModelProfileError(
            "DINOv2 source fingerprint mismatch"
        )


# ============================================================
# PRELOAD PROFILE VALIDATION
# ============================================================

def verify_horse_model_profile(detector_path):

    verify_file(
        detector_path,
        DETECTOR_SHA256,
    )

    # Match the existing legacy DINOv2 loader resolution order.
    backbone_path = next(
        (
            path for path in [
                Path(
                    "/app/weights/checkpoints/"
                    "dinov2_vits14_pretrain.pth"
                ),
                Path(
                    "./weights/checkpoints/"
                    "dinov2_vits14_pretrain.pth"
                ),
            ]
            if path.is_file()
        ),
        None,
    )

    if backbone_path is None:
        raise HorseModelProfileError(
            "Local DINOv2 checkpoint unavailable"
        )

    verify_file(
        backbone_path,
        BACKBONE_SHA256,
    )

    verify_dino_source(
        Path.home()
        / ".cache/torch/hub/facebookresearch_dinov2_main"
    )

    verify_file(
        DEFAULT_CHECKPOINT,
        ADAPTER_SHA256,
    )

    return dict(MODEL_SIGNATURES)
