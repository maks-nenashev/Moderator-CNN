"""
FindWay VIRS — Shared Vehicle Category Strategy.

Responsibilities:
    - Category-specific detection
    - Ambiguous object rejection
    - Category-specific ROI extraction
    - Global visual feature extraction

No physical identity decisions are made here.
"""

from __future__ import annotations

import math
import time

from PIL import Image

from app.items.config import (
    VehicleConfig,
)

from app.items.categories.base import (
    CategoryResult,
    CategoryStrategy,
)

from app.items.extractors.detector import YOLODetector
from app.items.extractors.embedding import DINOv2Embedder

from app.items.schemas import (
    BoundingBox,
    ItemCategory,
    ProcessingStatus,
)


# ============================================================
# VEHICLE CATEGORY STRATEGY
# ============================================================

class VehicleStrategy(CategoryStrategy):
    """Shared vehicle processing, parameterized by category settings."""

    def __init__(
        self,
        detector: YOLODetector,
        embedder: DINOv2Embedder,
        settings: VehicleConfig,
    ) -> None:

        self._detector = detector
        self._embedder = embedder
        self._settings = settings

    # --------------------------------------------------------
    # CATEGORY IDENTIFIER
    # --------------------------------------------------------

    @property
    def category(self) -> ItemCategory:
        return ItemCategory(self._settings.category)

    # --------------------------------------------------------
    # ROI EXTRACTION
    # --------------------------------------------------------

    def extract_roi(
        self,
        image: Image.Image,
        bbox: BoundingBox,
    ) -> Image.Image:
        """
        Expand the detected bounding box while preserving
        image boundaries and original object proportions.
        """

        padding = self._settings.roi_padding

        if not math.isfinite(padding) or padding < 0:
            raise ValueError("Invalid ROI padding")

        if bbox.x2 > image.width or bbox.y2 > image.height:
            raise ValueError("Bounding box exceeds image")

        box_width = bbox.x2 - bbox.x1
        box_height = bbox.y2 - bbox.y1

        padding_x = math.ceil(box_width * padding)
        padding_y = math.ceil(box_height * padding)

        x1 = max(0, bbox.x1 - padding_x)
        y1 = max(0, bbox.y1 - padding_y)

        x2 = min(image.width, bbox.x2 + padding_x)
        y2 = min(image.height, bbox.y2 + padding_y)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid vehicle ROI")

        return image.crop(
            (x1, y1, x2, y2)
        )

    # --------------------------------------------------------
    # CATEGORY ANALYSIS
    # --------------------------------------------------------

    def analyze(
        self,
        image: Image.Image,
    ) -> CategoryResult:
        """Extract independent vehicle visual evidence."""

        settings = self._settings

        # Stage 1: object detection.
        started = time.perf_counter()

        detections = self._detector.detect(
            image=image,
            category=self.category,
            class_id=settings.detection_class_id,
            class_name=settings.detection_class_name,
        )

        detection_ms = (
            time.perf_counter() - started
        ) * 1000

        # No object detected.
        if not detections:
            return CategoryResult(
                status=ProcessingStatus.NOT_DETECTED,
                warnings=(f"{self.category.value}_not_detected",),
                detection_ms=detection_ms,
            )

        # Multiple objects require explicit selection.
        if len(detections) > 1:
            return CategoryResult(
                status=ProcessingStatus.INSUFFICIENT_EVIDENCE,
                warnings=(f"multiple_{self.category.value}s_detected",),
                detection_ms=detection_ms,
            )

        detection = detections[0]

        # Stage 2: category-specific ROI extraction.
        started = time.perf_counter()

        roi = self.extract_roi(
            image,
            detection.bbox,
        )

        preprocessing_ms = (
            time.perf_counter() - started
        ) * 1000

        # Stage 3: global visual embedding.
        started = time.perf_counter()

        feature = self._embedder.extract(
            image=roi,
            namespace=settings.feature_namespace,
        )

        embedding_ms = (
            time.perf_counter() - started
        ) * 1000

        return CategoryResult(
            status=ProcessingStatus.PROCESSED,
            detection=detection,
            features=(feature,),
            roi=roi,
            detection_ms=detection_ms,
            preprocessing_ms=preprocessing_ms,
            embedding_ms=embedding_ms,
        )
