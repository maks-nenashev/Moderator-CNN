"""
FindWay VIRS — Local Visual Feature Extractor.

CPU-based SIFT keypoint and descriptor extraction.

Local descriptors remain independent from
global DINOv2 embeddings.
"""

from __future__ import annotations

import threading

from dataclasses import dataclass

import cv2
import numpy as np

from PIL import Image

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)


# ============================================================
# EXCEPTIONS
# ============================================================

class LocalFeatureError(RuntimeError):
    """Local feature extraction failure."""


# ============================================================
# LOCAL FEATURE REPRESENTATION
# ============================================================

@dataclass(frozen=True, slots=True)
class LocalFeatures:
    """Internal representation of SIFT features."""

    points: np.ndarray
    descriptors: np.ndarray

    image_width: int
    image_height: int

    algorithm: str = "sift"

    @property
    def count(self) -> int:
        return len(self.points)


# ============================================================
# SIFT FEATURE EXTRACTOR
# ============================================================

class SIFTExtractor:
    """Independent CPU local feature extraction engine."""

    DESCRIPTOR_DIMENSIONS = 128

    def __init__(
        self,
        config: VIRSConfig = DEFAULT_CONFIG,
    ) -> None:

        self._config = config
        self._lock = threading.Lock()

        max_features = config.geometric.max_features

        if max_features < 1:
            raise LocalFeatureError(
                "Invalid maximum feature count"
            )

        self._sift = cv2.SIFT_create(
            nfeatures=max_features,
        )

    # --------------------------------------------------------
    # IMAGE PREPARATION
    # --------------------------------------------------------

    def _prepare_image(
        self,
        image: Image.Image,
    ) -> np.ndarray:

        if not isinstance(image, Image.Image):
            raise LocalFeatureError(
                "Expected a PIL image"
            )

        width, height = image.size

        if width <= 0 or height <= 0:
            raise LocalFeatureError(
                "Invalid image dimensions"
            )

        if width * height > self._config.runtime.max_image_pixels:
            raise LocalFeatureError(
                "Image pixel limit exceeded"
            )

        if max(width, height) > self._config.runtime.max_image_dimension:
            raise LocalFeatureError(
                "Image dimension limit exceeded"
            )

        grayscale = np.asarray(
            image.convert("L"),
            dtype=np.uint8,
        )

        return np.ascontiguousarray(grayscale)

    # --------------------------------------------------------
    # LOCAL FEATURE EXTRACTION
    # --------------------------------------------------------

    def extract(
        self,
        image: Image.Image,
    ) -> LocalFeatures:

        grayscale = self._prepare_image(image)

        try:
            with self._lock:
                keypoints, descriptors = (
                    self._sift.detectAndCompute(
                        grayscale,
                        None,
                    )
                )

        except cv2.error as exc:
            raise LocalFeatureError(
                "SIFT extraction failed"
            ) from exc

        # Textureless images may contain no local features.
        # This is valid insufficient evidence, not an error.
        if not keypoints or descriptors is None:

            return LocalFeatures(
                points=np.empty(
                    (0, 2),
                    dtype=np.float32,
                ),
                descriptors=np.empty(
                    (0, self.DESCRIPTOR_DIMENSIONS),
                    dtype=np.float32,
                ),
                image_width=image.width,
                image_height=image.height,
            )

        points = np.asarray(
            [keypoint.pt for keypoint in keypoints],
            dtype=np.float32,
        )

        descriptors = np.ascontiguousarray(
            descriptors,
            dtype=np.float32,
        )

        if descriptors.shape != (
            len(points),
            self.DESCRIPTOR_DIMENSIONS,
        ):
            raise LocalFeatureError(
                "Unexpected SIFT descriptor shape"
            )

        if not np.isfinite(points).all():
            raise LocalFeatureError(
                "Non-finite keypoint coordinates"
            )

        if not np.isfinite(descriptors).all():
            raise LocalFeatureError(
                "Non-finite SIFT descriptors"
            )

        # Enforce a strict feature budget.
        # OpenCV may return additional tied-response keypoints.
        limit = self._config.geometric.max_features

        if len(points) > limit:

            responses = np.asarray(
                [keypoint.response for keypoint in keypoints]
            )

            indices = np.argsort(
                -responses,
                kind="stable",
            )[:limit]

            points = np.ascontiguousarray(
                points[indices]
            )

            descriptors = np.ascontiguousarray(
                descriptors[indices]
            )

        return LocalFeatures(
            points=points,
            descriptors=descriptors,
            image_width=image.width,
            image_height=image.height,
        )
