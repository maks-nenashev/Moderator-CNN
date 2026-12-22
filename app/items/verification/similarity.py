"""
FindWay VIRS — Global Visual Similarity Engine.

Responsibilities:
    - Feature space compatibility validation
    - Numerical integrity validation
    - Cosine similarity calculation

Similarity is evidence, not an identity decision.
"""

from __future__ import annotations

import numpy as np

from app.items.schemas import (
    FeatureType,
    VisualFeature,
)


# ============================================================
# EXCEPTIONS
# ============================================================

class SimilarityError(RuntimeError):
    """Visual similarity calculation failure."""


class IncompatibleFeaturesError(SimilarityError):
    """Features belong to incompatible vector spaces."""


# ============================================================
# COSINE SIMILARITY ENGINE
# ============================================================

class CosineSimilarityEngine:
    """Independent global visual similarity engine."""

    COMPATIBILITY_FIELDS = (
        "feature_type",
        "namespace",
        "model_id",
        "model_version",
        "checkpoint_sha256",
        "preprocessing_version",
        "dimensions",
    )

    # --------------------------------------------------------
    # FEATURE SPACE COMPATIBILITY
    # --------------------------------------------------------

    @classmethod
    def validate_compatibility(
        cls,
        feature_a: VisualFeature,
        feature_b: VisualFeature,
    ) -> None:
        """Reject comparisons across incompatible spaces."""

        if (
            feature_a.feature_type != FeatureType.GLOBAL_VISUAL
            or feature_b.feature_type != FeatureType.GLOBAL_VISUAL
        ):
            raise IncompatibleFeaturesError(
                "Expected global visual features"
            )

        mismatches = [
            field
            for field in cls.COMPATIBILITY_FIELDS
            if getattr(feature_a, field)
            != getattr(feature_b, field)
        ]

        if mismatches:
            raise IncompatibleFeaturesError(
                "Incompatible feature fields: "
                + ", ".join(mismatches)
            )

    # --------------------------------------------------------
    # NUMERICAL VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _prepare_vector(
        feature: VisualFeature,
    ) -> np.ndarray:
        """Validate and normalize a feature vector."""

        vector = np.asarray(
            feature.embedding,
            dtype=np.float64,
        )

        if vector.shape != (feature.dimensions,):
            raise SimilarityError(
                "Invalid embedding shape"
            )

        if not np.isfinite(vector).all():
            raise SimilarityError(
                "Non-finite embedding values"
            )

        norm = float(
            np.linalg.norm(vector)
        )

        if not np.isfinite(norm) or norm <= 1e-12:
            raise SimilarityError(
                "Invalid embedding norm"
            )

        return vector / norm

    # --------------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------------

    def compare(
        self,
        feature_a: VisualFeature,
        feature_b: VisualFeature,
    ) -> float:
        """
        Return cosine similarity in the interval [-1, 1].

        The result must not be interpreted as a probability
        of physical identity.
        """

        self.validate_compatibility(
            feature_a,
            feature_b,
        )

        vector_a = self._prepare_vector(feature_a)
        vector_b = self._prepare_vector(feature_b)

        similarity = float(
            np.dot(vector_a, vector_b)
        )

        if not np.isfinite(similarity):
            raise SimilarityError(
                "Non-finite cosine similarity"
            )

        # Protect against floating-point rounding errors.
        return float(
            np.clip(similarity, -1.0, 1.0)
        )
