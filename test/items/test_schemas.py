"""
Unit tests for FindWay VIRS data contracts.

No neural networks or checkpoints are required.
"""

import pytest

from pydantic import ValidationError

from app.items.schemas import (
    AnalyzeResponse,
    BoundingBox,
    FeatureType,
    GeometricEvidence,
    ItemCategory,
    ProcessingStatus,
    VerifyPairResponse,
    VisualFeature,
)


def make_feature(**overrides):
    data = {
        "feature_type": FeatureType.GLOBAL_VISUAL,
        "namespace": "virs.bicycle.global.v1",
        "model_id": "items_dinov2_vits14",
        "model_version": "1.0.0",
        "checkpoint_sha256": "a" * 64,
        "preprocessing_version": "items_rgb_pad_v1",
        "dimensions": 384,
        "normalized": True,
        "embedding": [1.0] + [0.0] * 383,
    }

    data.update(overrides)

    return VisualFeature(**data)


def test_valid_bounding_box():
    bbox = BoundingBox(
        x1=10,
        y1=20,
        x2=100,
        y2=200,
    )

    assert bbox.x2 == 100


def test_invalid_bounding_box():
    with pytest.raises(ValidationError):
        BoundingBox(
            x1=100,
            y1=20,
            x2=10,
            y2=200,
        )


def test_valid_embedding():
    feature = make_feature()

    assert len(feature.embedding) == 384


def test_invalid_embedding_dimensions():
    with pytest.raises(ValidationError):
        make_feature(embedding=[1.0, 0.0])


def test_invalid_embedding_normalization():
    with pytest.raises(ValidationError):
        make_feature(embedding=[0.0] * 384)


def test_non_finite_embedding():
    with pytest.raises(ValidationError):
        make_feature(
            embedding=[float("nan")] + [0.0] * 383
        )


def test_invalid_checkpoint_checksum():
    with pytest.raises(ValidationError):
        make_feature(checkpoint_sha256="invalid")


def test_valid_geometric_evidence():
    evidence = GeometricEvidence(
        algorithm="sift_ransac",
        keypoints_a=100,
        keypoints_b=120,
        tentative_matches=40,
        inliers_count=30,
        inlier_ratio=0.75,
        geometry_estimated=True,
    )

    assert evidence.inliers_count == 30


def test_invalid_geometric_evidence():
    with pytest.raises(ValidationError):
        GeometricEvidence(
            algorithm="sift_ransac",
            keypoints_a=100,
            keypoints_b=120,
            tentative_matches=10,
            inliers_count=20,
            inlier_ratio=0.5,
        )


def test_invalid_cosine_similarity():
    with pytest.raises(ValidationError):
        VerifyPairResponse(
            category=ItemCategory.BICYCLE,
            status=ProcessingStatus.PROCESSED,
            cosine_similarity=1.5,
            feature_namespace="virs.bicycle.global.v1",
        )


def test_valid_pair_response():
    response = VerifyPairResponse(
        category=ItemCategory.BICYCLE,
        status=ProcessingStatus.PROCESSED,
        cosine_similarity=0.87,
        feature_namespace="virs.bicycle.global.v1",
    )

    assert response.cosine_similarity == 0.87


def test_similarity_requires_namespace():
    with pytest.raises(ValidationError):
        VerifyPairResponse(
            category=ItemCategory.BICYCLE,
            status=ProcessingStatus.PROCESSED,
            cosine_similarity=0.87,
        )


def test_not_detected_response():
    response = AnalyzeResponse(
        category=ItemCategory.BICYCLE,
        status=ProcessingStatus.NOT_DETECTED,
    )

    assert response.features == []
    assert response.detection is None


def test_processed_response_requires_evidence():
    with pytest.raises(ValidationError):
        AnalyzeResponse(
            category=ItemCategory.BICYCLE,
            status=ProcessingStatus.PROCESSED,
        )
