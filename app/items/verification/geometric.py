"""
FindWay VIRS — Geometric Instance Verification.

SIFT descriptor matching, bidirectional consistency,
Lowe ratio filtering and RANSAC homography estimation.

Produces evidence, never a physical identity decision.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)

from app.items.extractors.local_features import (
    LocalFeatures,
)

from app.items.schemas import GeometricEvidence


# ============================================================
# EXCEPTIONS
# ============================================================

class GeometricVerificationError(RuntimeError):
    """Geometric verification failure."""


# ============================================================
# GEOMETRIC VERIFIER
# ============================================================

class GeometricVerifier:
    """Independent SIFT + RANSAC verification engine."""

    ALGORITHM = "sift_ransac_homography"

    def __init__(
        self,
        config: VIRSConfig = DEFAULT_CONFIG,
    ) -> None:

        self._config = config

    # --------------------------------------------------------
    # INSUFFICIENT EVIDENCE
    # --------------------------------------------------------

    def _empty_evidence(
        self,
        features_a: LocalFeatures,
        features_b: LocalFeatures,
        tentative_matches: int = 0,
    ) -> GeometricEvidence:

        return GeometricEvidence(
            algorithm=self.ALGORITHM,
            keypoints_a=features_a.count,
            keypoints_b=features_b.count,
            tentative_matches=tentative_matches,
            inliers_count=0,
            inlier_ratio=0.0,
            reprojection_error=None,
            geometry_estimated=False,
        )

    # --------------------------------------------------------
    # LOWE RATIO FILTER
    # --------------------------------------------------------

    def _ratio_filter(
        self,
        matches,
    ) -> dict[int, int]:

        threshold = (
            self._config.geometric.ratio_test_threshold
        )

        accepted = {}

        for neighbors in matches:

            if len(neighbors) < 2:
                continue

            best, second = neighbors

            if best.distance < threshold * second.distance:
                accepted[best.queryIdx] = best.trainIdx

        return accepted

    # --------------------------------------------------------
    # GEOMETRIC VERIFICATION
    # --------------------------------------------------------

    def verify(
        self,
        features_a: LocalFeatures,
        features_b: LocalFeatures,
    ) -> GeometricEvidence:

        settings = self._config.geometric

        if (
            features_a.count < 2
            or features_b.count < 2
        ):
            return self._empty_evidence(
                features_a,
                features_b,
            )

        try:
            matcher = cv2.BFMatcher(
                cv2.NORM_L2,
                crossCheck=False,
            )

            # Bidirectional nearest-neighbor matching.
            forward = matcher.knnMatch(
                features_a.descriptors,
                features_b.descriptors,
                k=2,
            )

            backward = matcher.knnMatch(
                features_b.descriptors,
                features_a.descriptors,
                k=2,
            )

            accepted_forward = self._ratio_filter(forward)
            accepted_backward = self._ratio_filter(backward)

            # Retain only mutually consistent matches.
            pairs = [
                (index_a, index_b)
                for index_a, index_b
                in accepted_forward.items()
                if accepted_backward.get(index_b) == index_a
            ]

            tentative_matches = len(pairs)

            minimum = max(
                4,
                settings.min_correspondences,
            )

            if tentative_matches < minimum:
                return self._empty_evidence(
                    features_a,
                    features_b,
                    tentative_matches,
                )

            points_a = np.asarray(
                [
                    features_a.points[index_a]
                    for index_a, _ in pairs
                ],
                dtype=np.float32,
            )

            points_b = np.asarray(
                [
                    features_b.points[index_b]
                    for _, index_b in pairs
                ],
                dtype=np.float32,
            )

            # Estimate geometric consistency.
            homography, mask = cv2.findHomography(
                points_a,
                points_b,
                method=cv2.RANSAC,
                ransacReprojThreshold=(
                    settings.ransac_reprojection_threshold
                ),
                maxIters=settings.ransac_max_iterations,
                confidence=settings.ransac_confidence,
            )

            if homography is None or mask is None:
                return self._empty_evidence(
                    features_a,
                    features_b,
                    tentative_matches,
                )

            if not np.isfinite(homography).all():
                return self._empty_evidence(
                    features_a,
                    features_b,
                    tentative_matches,
                )

            inlier_mask = mask.ravel().astype(bool)

            inliers_count = int(
                np.count_nonzero(inlier_mask)
            )

            if inliers_count < 4:
                return self._empty_evidence(
                    features_a,
                    features_b,
                    tentative_matches,
                )

            # Calculate forward reprojection error in pixels.
            projected = cv2.perspectiveTransform(
                points_a[inlier_mask].reshape(-1, 1, 2),
                homography,
            ).reshape(-1, 2)

            errors = np.linalg.norm(
                projected - points_b[inlier_mask],
                axis=1,
            )

            if not np.isfinite(errors).all():
                return self._empty_evidence(
                    features_a,
                    features_b,
                    tentative_matches,
                )

            return GeometricEvidence(
                algorithm=self.ALGORITHM,
                keypoints_a=features_a.count,
                keypoints_b=features_b.count,
                tentative_matches=tentative_matches,
                inliers_count=inliers_count,
                inlier_ratio=(
                    inliers_count / tentative_matches
                ),
                reprojection_error=float(
                    np.mean(errors)
                ),
                geometry_estimated=True,
            )

        except cv2.error as exc:
            raise GeometricVerificationError(
                "Geometric verification failed"
            ) from exc
