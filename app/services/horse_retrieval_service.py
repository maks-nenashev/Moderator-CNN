"""
FindWay — Equine Retrieval Service.

Versioned Full ROI visual descriptor extraction.

Produces independent frozen and M01-adapted embeddings.
Does not perform automatic identity confirmation.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from PIL import Image

from app.services.horse_metric_adapter import (
    EquineMetricAdapter,
)


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

DETECTION_CONFIDENCE = 0.50
EMBEDDING_DIMENSION = 384

FROZEN_NAMESPACE = "horse.dinov2.v1.full_roi"
ADAPTED_NAMESPACE = "horse.dinov2.m01.v1.full_roi"

ROI_POLICY = "full_detector_roi.v1"


# ============================================================
# DOMAIN ERRORS
# ============================================================

class HorseRetrievalError(RuntimeError):
    """Equine retrieval pipeline failure."""


# ============================================================
# RETRIEVAL RESULT
# ============================================================

@dataclass
class HorseRetrievalResult:

    status: str

    bbox: tuple[int, int, int, int] | None = None

    confidence: float = 0.0

    roi_policy: str = ROI_POLICY

    embeddings: dict[str, np.ndarray] = field(
        default_factory=dict
    )


# ============================================================
# HORSE RETRIEVAL SERVICE
# ============================================================

class HorseRetrievalService:

    def __init__(
        self,
        detector,
        embedder: Callable[[Image.Image], np.ndarray],
        adapter: EquineMetricAdapter,
    ):
        """
        Dependency injection.

        Model lifecycle is controlled externally.
        No checkpoint loading or network access occurs here.
        """

        self.detector = detector
        self.embedder = embedder
        self.adapter = adapter

    # ========================================================
    # FULL ROI EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_full_roi(
        image: Image.Image,
        box,
    ) -> tuple[
        Image.Image,
        tuple[int, int, int, int],
    ]:

        coordinates = [
            float(value)
            for value in box.xyxy[0].tolist()
        ]

        if (
            len(coordinates) != 4
            or not np.isfinite(coordinates).all()
        ):
            raise HorseRetrievalError(
                "Invalid detector bounding box"
            )

        x1, y1, x2, y2 = map(int, coordinates)

        # Clip detector ROI to image boundaries.
        x1 = max(0, min(image.width - 1, x1))
        y1 = max(0, min(image.height - 1, y1))

        x2 = max(0, min(image.width, x2))
        y2 = max(0, min(image.height, y2))

        if x2 <= x1 or y2 <= y1:
            raise HorseRetrievalError(
                "Empty detector ROI"
            )

        bbox = (x1, y1, x2, y2)

        return image.crop(bbox), bbox

    # ========================================================
    # EMBEDDING VALIDATION
    # ========================================================

    @staticmethod
    def _validate_embedding(
        embedding: np.ndarray,
    ) -> np.ndarray:

        vector = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if vector.shape != (EMBEDDING_DIMENSION,):
            raise HorseRetrievalError(
                "Expected 384-dimensional embedding"
            )

        if not np.isfinite(vector).all():
            raise HorseRetrievalError(
                "Embedding contains NaN or Inf"
            )

        if not np.isclose(
            np.linalg.norm(vector),
            1.0,
            atol=2e-6,
            rtol=0,
        ):
            raise HorseRetrievalError(
                "Embedding is not L2-normalized"
            )

        return vector

    # ========================================================
    # MAIN EXTRACTION PIPELINE
    # ========================================================

    def extract(
        self,
        image: Image.Image,
    ) -> HorseRetrievalResult:

        if not isinstance(image, Image.Image):
            raise HorseRetrievalError(
                "Expected PIL image"
            )

        if image.width <= 0 or image.height <= 0:
            raise HorseRetrievalError("Empty image")

        image = image.convert("RGB")

        # Stage 1: Horse head detection.
        results = self.detector(
            image,
            conf=DETECTION_CONFIDENCE,
            device="cpu",
            verbose=False,
        )

        if not results or results[0].boxes is None:
            raise HorseRetrievalError(
                "Invalid detector response"
            )

        boxes = results[0].boxes

        if len(boxes) == 0:
            return HorseRetrievalResult(
                status="no_horse_detected",
            )

        # Select the highest-confidence valid detection.
        candidates = []

        for box in boxes:

            confidence = float(box.conf[0])

            if not np.isfinite(confidence):
                raise HorseRetrievalError(
                    "Invalid detector confidence"
                )

            if not 0.0 <= confidence <= 1.0:
                raise HorseRetrievalError(
                    "Detector confidence outside valid range"
                )

            if confidence >= DETECTION_CONFIDENCE:
                candidates.append(
                    (confidence, box)
                )

        if not candidates:
            return HorseRetrievalResult(
                status="no_horse_detected",
            )

        confidence, best_box = max(
            candidates,
            key=lambda candidate: candidate[0],
        )

        # Stage 2: Full ROI, without masking or tight crop.
        crop, bbox = self._extract_full_roi(
            image,
            best_box,
        )

        # Stage 3: Frozen DINOv2 embedding.
        frozen = self._validate_embedding(
            self.embedder(crop)
        )

        # Stage 4: M01 metric adaptation.
        adapted = self._validate_embedding(
            self.adapter.adapt_embedding(frozen)
        )

        # Stage 5: Independent feature spaces.
        return HorseRetrievalResult(
            status="success",
            bbox=bbox,
            confidence=confidence,
            embeddings={
                FROZEN_NAMESPACE: frozen,
                ADAPTED_NAMESPACE: adapted,
            },
        )
