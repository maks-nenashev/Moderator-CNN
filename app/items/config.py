"""
FindWay VIRS — Visual Instance Retrieval System.

Centralized configuration for independent visual
instance retrieval subsystem.

Design principles:
    - Offline model loading
    - CPU-first inference
    - Independent model checkpoints
    - Explicit resource limits
    - Category-specific configuration
    - No model initialization during import
"""

import os
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Final


# ============================================================
# SYSTEM METADATA
# ============================================================

SYSTEM_NAME: Final[str] = "FindWay VIRS"
SYSTEM_VERSION: Final[str] = "1.0.0"
SCHEMA_VERSION: Final[str] = "1.0"


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR: Final[Path] = Path(__file__).resolve().parents[2]

ITEMS_MODELS_DIR: Final[Path] = BASE_DIR / "models" / "items"

DETECTION_DIR: Final[Path] = ITEMS_MODELS_DIR / "detection"
EMBEDDING_DIR: Final[Path] = ITEMS_MODELS_DIR / "embedding"
OCR_DIR: Final[Path] = ITEMS_MODELS_DIR / "ocr"

MANIFEST_PATH: Final[Path] = ITEMS_MODELS_DIR / "manifest.json"

DATASETS_DIR: Final[Path] = BASE_DIR / "datasets" / "items"
RUNS_DIR: Final[Path] = BASE_DIR / "runs" / "items"


# ============================================================
# RUNTIME CONFIGURATION
# ============================================================

@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Resource limits for the VIRS inference subsystem."""

    device: str = "cpu"

    # Maximum concurrent heavy inference jobs.
    max_concurrent_inference: int = 1

    # PyTorch thread configuration.
    torch_num_threads: int = 4
    torch_num_interop_threads: int = 1

    # Image processing limits.
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_image_dimension: int = 2048

    # Production security and reproducibility.
    offline_mode: bool = True
    verify_checksums: bool = True


# ============================================================
# OBJECT DETECTION
# ============================================================

@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Shared object detection parameters."""

    model_id: str = "items_yolov8n"

    image_size: int = 640

    confidence_threshold: float = 0.40
    iou_threshold: float = 0.45

    max_detections: int = 10


# ============================================================
# GLOBAL VISUAL EMBEDDINGS
# ============================================================

@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Independent DINOv2 feature extraction parameters."""

    model_id: str = "items_dinov2_vits14"
    projection_model_id: str | None = None
    architecture: str = "dinov2_vits14"

    dimensions: int = 384
    image_size: int = 224

    normalize_embeddings: bool = True

    preprocessing_version: str = "items_rgb_pad_v1"

    imagenet_mean: tuple[float, float, float] = (
        0.485,
        0.456,
        0.406,
    )

    imagenet_std: tuple[float, float, float] = (
        0.229,
        0.224,
        0.225,
    )


# ============================================================
# GEOMETRIC VERIFICATION
# ============================================================

@dataclass(frozen=True, slots=True)
class GeometricConfig:
    """Local feature matching and geometric verification."""

    algorithm: str = "sift"

    max_features: int = 2048

    ratio_test_threshold: float = 0.75

    ransac_reprojection_threshold: float = 4.0
    ransac_confidence: float = 0.995
    ransac_max_iterations: int = 2000

    min_correspondences: int = 8

    # Optional expensive verification stage.
    enable_loftr: bool = False


# ============================================================
# BICYCLE CATEGORY
# ============================================================

@dataclass(frozen=True, slots=True)
class BicycleConfig:
    """Category-specific bicycle retrieval configuration."""

    category: str = "bicycle"

    # COCO class identifier.
    detection_class_id: int = 1
    detection_class_name: str = "bicycle"

    # Expand detected ROI by 5% on each side.
    roi_padding: float = 0.05

    retrieval_top_k: int = 20
    verification_top_k: int = 5

    # Independent feature namespace.
    feature_namespace: str = "virs.bicycle.global.v1"

    # Requires experimental calibration.
    identity_threshold: float | None = None
    match_min_similarity: float | None = None


# ============================================================
# ROOT CONFIGURATION
# ============================================================

@dataclass(frozen=True, slots=True)
class VIRSConfig:
    """Root configuration for FindWay VIRS."""

    runtime: RuntimeConfig = field(
        default_factory=RuntimeConfig
    )

    detection: DetectionConfig = field(
        default_factory=DetectionConfig
    )

    embedding: EmbeddingConfig = field(
        default_factory=EmbeddingConfig
    )

    geometric: GeometricConfig = field(
        default_factory=GeometricConfig
    )

    bicycle: BicycleConfig = field(
        default_factory=BicycleConfig
    )


# ============================================================
# DEFAULT CONFIGURATION INSTANCE
# ============================================================

ACTIVE_BICYCLE_DETECTOR = os.getenv(
    "VIRS_BICYCLE_DETECTOR",
    "coco",
)

ACTIVE_BICYCLE_REID = os.getenv(
    "VIRS_BICYCLE_REID",
    "projection_v1",
)

if ACTIVE_BICYCLE_REID not in ("baseline", "projection_v1"):
    raise ValueError("Unsupported bicycle ReID profile")

if (
    ACTIVE_BICYCLE_REID == "projection_v1"
    and ACTIVE_BICYCLE_DETECTOR != "coco"
):
    raise ValueError("Bicycle ReID v1 requires COCO detector")

if ACTIVE_BICYCLE_DETECTOR == "bicycle_v1":
    _base_config = VIRSConfig(
        detection=DetectionConfig(
            model_id="items_yolov8n_bicycle",
        ),
        bicycle=BicycleConfig(
            feature_namespace="virs.bicycle.global.v2",
        ),
    )
elif ACTIVE_BICYCLE_DETECTOR == "coco":
    _base_config = (
        VIRSConfig(
            embedding=EmbeddingConfig(
                projection_model_id="findway_bicycle_reid_v1",
            ),
            bicycle=BicycleConfig(
                feature_namespace="virs.bicycle.global.v3",
            ),
        )
        if ACTIVE_BICYCLE_REID == "projection_v1"
        else VIRSConfig()
    )
else:
    raise ValueError("Unsupported VIRS bicycle detector")


def _resolve_feature_space(config: VIRSConfig) -> VIRSConfig:
    """Resolve the feature space from active model artifacts."""

    manifest = json.loads(MANIFEST_PATH.read_text())
    models = manifest["models"]

    model_ids = (
        config.detection.model_id,
        config.embedding.model_id,
        config.embedding.projection_model_id,
    )

    artifacts = {
        key: {
            field: models[key].get(field)
            for field in ("sha256", "version", "source_revision")
        }
        for key in model_ids if key is not None
    }

    identity = {
        "artifacts": artifacts,
        "detection": asdict(config.detection),
        "embedding": asdict(config.embedding),
        "roi": config.bicycle.roi_padding,
        "class_id": config.bicycle.detection_class_id,
    }

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()

    namespace = f"{config.bicycle.feature_namespace}.{digest}"

    calibration = manifest.get("calibration", {}).get("bicycle", {})
    threshold = calibration.get("match_min_similarity")

    if (
        calibration.get("namespace") != namespace
        or type(threshold) not in (int, float)
        or not 0 < threshold <= 1
    ):
        threshold = None

    return replace(
        config,
        bicycle=replace(
            config.bicycle,
            feature_namespace=namespace,
            match_min_similarity=threshold,
        ),
    )


DEFAULT_CONFIG: Final[VIRSConfig] = _resolve_feature_space(_base_config)
