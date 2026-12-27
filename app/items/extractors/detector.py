"""
FindWay VIRS — Object Detection Engine.

Responsibilities:
    - Independent local YOLO initialization
    - Category-aware object detection
    - Bounding box validation
    - Thread-safe inference
    - CPU-first execution

Identity decisions and feature extraction belong
to separate VIRS components.
"""

from __future__ import annotations

import math
import threading

from typing import Any

import numpy as np

from PIL import Image

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)

from app.items.registry import (
    ModelArtifact,
    VIRSModelRegistry,
)

from app.items.schemas import (
    BoundingBox,
    DetectionResult,
    ItemCategory,
)


# ============================================================
# EXCEPTIONS
# ============================================================

class DetectionError(RuntimeError):
    """Object detection failure."""


# ============================================================
# LOCAL MODEL LOADER
# ============================================================

def load_yolo_model(artifact: ModelArtifact) -> Any:
    """
    Initialize YOLO from a validated local checkpoint.

    No remote model identifier or explicit download fallback.
    """

    from ultralytics import YOLO

    if artifact.framework != "ultralytics":
        raise DetectionError("Unexpected model framework")

    if artifact.architecture != "yolov8n":
        raise DetectionError("Unexpected model architecture")

    if artifact.task != "object_detection":
        raise DetectionError("Unexpected model task")

    if not artifact.path.is_file():
        raise DetectionError("Local YOLO checkpoint missing")

    model = YOLO(
        str(artifact.path),
        task="detect",
    )

    names = model.names

    if artifact.model_id == "items_yolov8n_bicycle":
        if len(names) != 1 or 0 not in names:
            raise DetectionError(
                "Unexpected bicycle checkpoint class mapping"
            )
    else:
        if len(names) != 80 or names.get(1) != "bicycle":
            raise DetectionError("Unexpected COCO class mapping")

    return model


# ============================================================
# YOLO DETECTION ENGINE
# ============================================================

class YOLODetector:
    """
    Shared category-aware object detector.

    One detector instance should be shared by the pipeline.
    The inference lock protects the stateful YOLO predictor.
    """

    def __init__(
        self,
        registry: VIRSModelRegistry,
        config: VIRSConfig = DEFAULT_CONFIG,
    ) -> None:

        self._registry = registry
        self._config = config
        self._inference_lock = threading.Lock()

    # --------------------------------------------------------
    # MODEL IDENTIFIER
    # --------------------------------------------------------

    @property
    def model_id(self) -> str:
        """Return configured detection model identifier."""

        return self._config.detection.model_id

    # --------------------------------------------------------
    # IMAGE PREPARATION
    # --------------------------------------------------------

    def _prepare_image(
        self,
        image: Image.Image,
    ) -> np.ndarray:
        """Convert PIL RGB image to contiguous BGR array."""

        if not isinstance(image, Image.Image):
            raise DetectionError("Expected a PIL image")

        width, height = image.size

        if width <= 0 or height <= 0:
            raise DetectionError("Invalid image dimensions")

        if width * height > self._config.runtime.max_image_pixels:
            raise DetectionError("Image pixel limit exceeded")

        rgb = np.asarray(image.convert("RGB"))

        return np.ascontiguousarray(
            rgb[:, :, ::-1]
        )

    # --------------------------------------------------------
    # BOUNDING BOX VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _make_bbox(
        coordinates: list[float],
        width: int,
        height: int,
    ) -> BoundingBox | None:
        """Clamp detector coordinates to image boundaries."""

        if len(coordinates) != 4:
            return None

        if not all(math.isfinite(v) for v in coordinates):
            return None

        x1, y1, x2, y2 = coordinates

        x1 = max(0, min(width, math.floor(x1)))
        y1 = max(0, min(height, math.floor(y1)))

        x2 = max(0, min(width, math.ceil(x2)))
        y2 = max(0, min(height, math.ceil(y2)))

        if x2 <= x1 or y2 <= y1:
            return None

        return BoundingBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )

    # --------------------------------------------------------
    # CATEGORY-AWARE INFERENCE
    # --------------------------------------------------------

    def detect(
        self,
        image: Image.Image,
        category: ItemCategory,
        class_id: int,
        class_name: str,
    ) -> list[DetectionResult]:
        """Return detections for the requested object class."""

        source = self._prepare_image(image)

        width, height = image.size

        settings = self._config.detection

        with self._inference_lock:

            model = self._registry.get_model(
                self.model_id
            )

            artifact = self._registry.get_artifact(
                self.model_id
            )

            native_class_id = class_id

            if artifact.model_id == "items_yolov8n_bicycle":
                if class_id != 1 or class_name != "bicycle":
                    raise DetectionError(
                        "Specialized detector supports bicycles only"
                    )

                native_class_id = 0

            elif model.names.get(class_id) != class_name:
                raise DetectionError(
                    "Requested class does not match model mapping"
                )

            try:
                predictions = model.predict(
                    source=source,
                    device=self._config.runtime.device,
                    imgsz=settings.image_size,
                    conf=settings.confidence_threshold,
                    iou=settings.iou_threshold,
                    classes=[native_class_id],
                    max_det=settings.max_detections,
                    verbose=False,
                    save=False,
                    stream=False,
                )

            except Exception as exc:
                raise DetectionError(
                    "YOLO inference failed"
                ) from exc

            detections: list[DetectionResult] = []

            for prediction in predictions:

                boxes = prediction.boxes

                if boxes is None:
                    continue

                coordinates = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                classes = boxes.cls.cpu().tolist()

                for coords, confidence, detected_class in zip(
                    coordinates,
                    confidences,
                    classes,
                    strict=True,
                ):

                    if int(detected_class) != native_class_id:
                        continue

                    if not math.isfinite(confidence):
                        continue

                    if not (
                        settings.confidence_threshold
                        <= confidence
                        <= 1.0
                    ):
                        continue

                    bbox = self._make_bbox(
                        coords,
                        width,
                        height,
                    )

                    if bbox is None:
                        continue

                    detections.append(
                        DetectionResult(
                            category=category,
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            bbox=bbox,
                            model_id=artifact.model_id,
                            model_version=artifact.version,
                        )
                    )

        return sorted(
            detections,
            key=lambda result: result.confidence,
            reverse=True,
        )
