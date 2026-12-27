"""
FindWay VIRS — Pair Verification Integration Tests.

Uses mocked ML components and synthetic images.
"""

import io

from unittest.mock import Mock

import pytest

from PIL import Image

from app.items.categories.base import CategoryResult
from app.items.categories.bicycle import BicycleStrategy

from app.items.pipeline import (
    VIRSPipeline,
    PipelineBusyError,
    ImageValidationError,
)

from app.items.schemas import (
    BoundingBox,
    DetectionResult,
    FeatureType,
    GeometricEvidence,
    ItemCategory,
    ProcessingStatus,
    VisualFeature,
)

from app.items.verification.pair import (
    PairVerificationService,
    PairVerificationError,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def payload():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (100, 100),
        "white",
    ).save(buffer, format="PNG")

    return buffer.getvalue()


@pytest.fixture
def detection():

    return DetectionResult(
        category=ItemCategory.BICYCLE,
        class_id=1,
        class_name="bicycle",
        confidence=0.9,
        bbox=BoundingBox(
            x1=10,
            y1=10,
            x2=90,
            y2=90,
        ),
        model_id="items_yolov8n",
        model_version="1.0.0",
    )


@pytest.fixture
def feature():

    return VisualFeature(
        feature_type=FeatureType.GLOBAL_VISUAL,
        namespace="virs.bicycle.global.v1",
        model_id="items_dinov2_vits14",
        model_version="1.0.0",
        checkpoint_sha256="a" * 64,
        preprocessing_version="items_rgb_pad_v1",
        dimensions=384,
        normalized=True,
        embedding=[1.0] + [0.0] * 383,
    )


@pytest.fixture
def evidence():

    return GeometricEvidence(
        algorithm="sift_ransac_homography",
        keypoints_a=100,
        keypoints_b=100,
        tentative_matches=80,
        inliers_count=72,
        inlier_ratio=0.9,
        reprojection_error=0.15,
        geometry_estimated=True,
    )


@pytest.fixture
def components(detection, feature, evidence):

    detector = Mock()
    detector.detect.return_value = [detection]

    embedder = Mock()
    embedder.extract.return_value = feature

    extractor = Mock()
    geometric = Mock()

    geometric.verify.return_value = evidence

    strategy = BicycleStrategy(
        detector=detector,
        embedder=embedder,
    )

    pipeline = VIRSPipeline(
        strategies=(strategy,),
    )

    service = PairVerificationService(
        extractor=extractor,
        geometric=geometric,
    )

    pipeline._pair_service = service

    return (
        pipeline,
        detector,
        embedder,
        extractor,
        geometric,
        service,
    )


# ============================================================
# SUCCESSFUL PAIR VERIFICATION
# ============================================================

def test_successful_pair(components, payload):

    pipeline, *_ = components

    result = pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.PROCESSED

    assert result.cosine_similarity == pytest.approx(1.0)

    assert result.geometric_evidence.inliers_count == 72

    assert result.feature_namespace == (
        "virs.bicycle.global.v1"
    )


def test_no_duplicate_detection(components, payload):

    pipeline, detector, embedder, extractor, _, _ = components

    pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    assert detector.detect.call_count == 2
    assert embedder.extract.call_count == 2
    assert extractor.extract.call_count == 2


def test_same_roi_reused(components, payload):

    pipeline, _, embedder, extractor, _, _ = components

    pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    global_calls = embedder.extract.call_args_list
    local_calls = extractor.extract.call_args_list

    for global_call, local_call in zip(
        global_calls,
        local_calls,
        strict=True,
    ):
        assert (
            global_call.kwargs["image"]
            is local_call.args[0]
        )


# ============================================================
# INSUFFICIENT EVIDENCE
# ============================================================

def test_pair_without_detection(components, payload):

    pipeline, detector, _, extractor, _, _ = components

    detector.detect.return_value = []

    result = pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == (
        ProcessingStatus.INSUFFICIENT_EVIDENCE
    )

    assert result.cosine_similarity is None

    extractor.extract.assert_not_called()


def test_pair_without_geometry(components, payload):

    pipeline, _, _, _, geometric, _ = components

    geometric.verify.return_value = GeometricEvidence(
        algorithm="sift_ransac_homography",
        keypoints_a=100,
        keypoints_b=100,
        tentative_matches=0,
        inliers_count=0,
        inlier_ratio=0.0,
        reprojection_error=None,
        geometry_estimated=False,
    )

    result = pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == (
        ProcessingStatus.INSUFFICIENT_EVIDENCE
    )

    assert result.cosine_similarity == pytest.approx(1.0)

    assert not result.geometric_evidence.geometry_estimated


def test_missing_roi_rejected(
    components,
    detection,
    feature,
):

    *_, service = components

    result = CategoryResult(
        status=ProcessingStatus.PROCESSED,
        detection=detection,
        features=(feature,),
        roi=None,
    )

    with pytest.raises(PairVerificationError):
        service.verify(result, result)


# ============================================================
# RESOURCE ADMISSION AND FAILURE HANDLING
# ============================================================

def test_unsupported_pair_category(components, payload):

    pipeline, detector, *_ = components

    result = pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.CAR,
    )

    assert result.status == ProcessingStatus.UNSUPPORTED

    detector.detect.assert_not_called()


def test_shared_capacity(components, payload):

    pipeline, detector, *_ = components

    assert pipeline._capacity.acquire(blocking=False)

    try:
        with pytest.raises(PipelineBusyError):
            pipeline.verify_pair(
                payload,
                payload,
                ItemCategory.BICYCLE,
            )

        detector.detect.assert_not_called()

    finally:
        pipeline._capacity.release()


def test_invalid_candidate_rejected_before_inference(
    components,
    payload,
):

    pipeline, detector, *_ = components

    with pytest.raises(ImageValidationError):
        pipeline.verify_pair(
            payload,
            b"invalid-image",
            ItemCategory.BICYCLE,
        )

    detector.detect.assert_not_called()


def test_capacity_released_after_pair_failure(
    components,
    payload,
):

    pipeline, _, _, extractor, _, _ = components

    extractor.extract.side_effect = RuntimeError(
        "Synthetic local extraction failure"
    )

    with pytest.raises(RuntimeError):
        pipeline.verify_pair(
            payload,
            payload,
            ItemCategory.BICYCLE,
        )

    extractor.extract.side_effect = None

    result = pipeline.verify_pair(
        payload,
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.PROCESSED


def test_analyze_remains_available(components, payload):

    pipeline, _, _, extractor, _, _ = components

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.PROCESSED

    extractor.extract.assert_not_called()
