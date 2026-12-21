"""
FindWay VIRS — Pair Verification Service.

Combines independent global and geometric evidence.

Responsibilities:
    - Validate category processing results
    - Compare compatible global embeddings
    - Extract local features from retained ROIs
    - Estimate geometric consistency

No identity thresholds or final identity decisions.
"""

from __future__ import annotations

import time

from dataclasses import dataclass

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)

from app.items.categories.base import CategoryResult

from app.items.extractors.local_features import (
    SIFTExtractor,
)

from app.items.verification.geometric import (
    GeometricVerifier,
)

from app.items.verification.similarity import (
    CosineSimilarityEngine,
)

from app.items.schemas import (
    FeatureType,
    GeometricEvidence,
    ProcessingStatus,
    VisualFeature,
)


# ============================================================
# EXCEPTIONS
# ============================================================

class PairVerificationError(RuntimeError):
    """Invalid pair verification input or evidence."""


# ============================================================
# INTERNAL PAIR RESULT
# ============================================================

@dataclass(frozen=True, slots=True)
class PairEvidence:
    """Independent evidence produced by pair verification."""

    status: ProcessingStatus

    cosine_similarity: float | None = None
    feature_namespace: str | None = None

    geometric_evidence: GeometricEvidence | None = None

    warnings: tuple[str, ...] = ()

    verification_ms: float = 0.0


# ============================================================
# PAIR VERIFICATION SERVICE
# ============================================================

class PairVerificationService:
    """Compare two independently processed object images."""

    def __init__(
        self,
        config: VIRSConfig = DEFAULT_CONFIG,
        *,
        extractor: SIFTExtractor | None = None,
        geometric: GeometricVerifier | None = None,
        similarity: CosineSimilarityEngine | None = None,
    ) -> None:

        self._extractor = (
            extractor
            if extractor is not None
            else SIFTExtractor(config)
        )

        self._geometric = (
            geometric
            if geometric is not None
            else GeometricVerifier(config)
        )

        self._similarity = (
            similarity
            if similarity is not None
            else CosineSimilarityEngine()
        )

    # --------------------------------------------------------
    # GLOBAL FEATURE SELECTION
    # --------------------------------------------------------

    @staticmethod
    def _global_feature(
        result: CategoryResult,
    ) -> VisualFeature:

        features = [
            feature
            for feature in result.features
            if feature.feature_type == FeatureType.GLOBAL_VISUAL
        ]

        if len(features) != 1:
            raise PairVerificationError(
                "Expected exactly one global visual feature"
            )

        return features[0]

    # --------------------------------------------------------
    # PAIR VERIFICATION
    # --------------------------------------------------------

    def verify(
        self,
        result_a: CategoryResult,
        result_b: CategoryResult,
    ) -> PairEvidence:

        started = time.perf_counter()

        warnings = []

        # Preserve unsuccessful category processing evidence.
        for label, result in (
            ("query", result_a),
            ("candidate", result_b),
        ):

            warnings.extend(
                f"{label}:{warning}"
                for warning in result.warnings
            )

            if result.status != ProcessingStatus.PROCESSED:
                warnings.append(
                    f"{label}:{result.status.value}"
                )

        if (
            result_a.status != ProcessingStatus.PROCESSED
            or result_b.status != ProcessingStatus.PROCESSED
        ):
            return PairEvidence(
                status=ProcessingStatus.INSUFFICIENT_EVIDENCE,
                warnings=tuple(warnings),
                verification_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        if result_a.roi is None or result_b.roi is None:
            raise PairVerificationError(
                "Processed category result has no retained ROI"
            )

        if (
            result_a.detection is None
            or result_b.detection is None
        ):
            raise PairVerificationError(
                "Processed category result has no detection"
            )

        if (
            result_a.detection.category
            != result_b.detection.category
        ):
            raise PairVerificationError(
                "Cannot compare different object categories"
            )

        # Signal A: global visual similarity.
        feature_a = self._global_feature(result_a)
        feature_b = self._global_feature(result_b)

        cosine = self._similarity.compare(
            feature_a,
            feature_b,
        )

        # Signal B: independent local geometric evidence.
        local_a = self._extractor.extract(
            result_a.roi
        )

        local_b = self._extractor.extract(
            result_b.roi
        )

        geometric = self._geometric.verify(
            local_a,
            local_b,
        )

        status = ProcessingStatus.PROCESSED

        if not geometric.geometry_estimated:
            status = ProcessingStatus.INSUFFICIENT_EVIDENCE

            warnings.append(
                "geometric_consistency_not_established"
            )

        return PairEvidence(
            status=status,
            cosine_similarity=cosine,
            feature_namespace=feature_a.namespace,
            geometric_evidence=geometric,
            warnings=tuple(warnings),
            verification_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
