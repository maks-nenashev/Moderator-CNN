"""
FindWay VIRS — Category and Pipeline Unit Tests.

Tests use synthetic images and mocked ML components.
"""

import hashlib
import io

from dataclasses import replace
from unittest.mock import Mock

import pytest

from PIL import Image

from app.items.config import DEFAULT_CONFIG

from app.items.categories.bicycle import BicycleStrategy

from app.items.pipeline import (
    VIRSPipeline,
    PipelineError,
    PipelineBusyError,
    ImageValidationError,
)

from app.items.schemas import (
    BoundingBox,
    DetectionResult,
    FeatureType,
    ItemCategory,
    ProcessingStatus,
    VisualFeature,
)


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def image():
    return Image.new(
        "RGB",
        (1000, 1000),
        color="white",
    )


@pytest.fixture
def payload(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def detection():
    return DetectionResult(
        category=ItemCategory.BICYCLE,
        class_id=1,
        class_name="bicycle",
        confidence=0.85,
        bbox=BoundingBox(
            x1=42,
            y1=287,
            x2=959,
            y2=857,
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
def components(detection, feature):

    detector = Mock()
    detector.detect.return_value = [detection]

    embedder = Mock()
    embedder.extract.return_value = feature

    strategy = BicycleStrategy(
        detector=detector,
        embedder=embedder,
    )

    pipeline = VIRSPipeline(
        strategies=(strategy,),
    )

    return pipeline, strategy, detector, embedder


# ============================================================
# CATEGORY TESTS
# ============================================================

def test_bicycle_category(components):

    _, strategy, _, _ = components

    assert strategy.category == ItemCategory.BICYCLE


def test_roi_padding(components, image, detection):

    _, strategy, _, _ = components

    roi = strategy.extract_roi(
        image,
        detection.bbox,
    )

    assert roi.size == (1000, 628)


def test_roi_boundary_clamping(components, image):

    _, strategy, _, _ = components

    bbox = BoundingBox(
        x1=0,
        y1=0,
        x2=1000,
        y2=1000,
    )

    roi = strategy.extract_roi(image, bbox)

    assert roi.size == image.size


def test_no_detection(components, payload):

    pipeline, _, detector, embedder = components

    detector.detect.return_value = []

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.NOT_DETECTED
    assert result.features == []

    embedder.extract.assert_not_called()


def test_multiple_detections(
    components,
    payload,
    detection,
):

    pipeline, _, detector, embedder = components

    detector.detect.return_value = [
        detection,
        detection,
    ]

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == (
        ProcessingStatus.INSUFFICIENT_EVIDENCE
    )

    assert "multiple_bicycles_detected" in result.warnings

    embedder.extract.assert_not_called()


# ============================================================
# PIPELINE TESTS
# ============================================================

def test_successful_analysis(components, payload):

    pipeline, _, detector, embedder = components

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.PROCESSED
    assert len(result.features) == 1
    assert result.features[0].dimensions == 384
    assert result.image.width == 1000
    assert result.image.height == 1000
    assert result.timing.total_ms > 0

    detector.detect.assert_called_once()
    embedder.extract.assert_called_once()


def test_image_checksum(components, payload):

    pipeline, _, _, _ = components

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.image.sha256 == (
        hashlib.sha256(payload).hexdigest()
    )


def test_unsupported_category(components, payload):

    pipeline, _, detector, embedder = components

    result = pipeline.analyze(
        payload,
        ItemCategory.CAR,
    )

    assert result.status == ProcessingStatus.UNSUPPORTED

    detector.detect.assert_not_called()
    embedder.extract.assert_not_called()


def test_empty_payload(components):

    pipeline, _, _, _ = components

    with pytest.raises(ImageValidationError):
        pipeline.analyze(
            b"",
            ItemCategory.BICYCLE,
        )


def test_invalid_image(components):

    pipeline, _, _, _ = components

    with pytest.raises(ImageValidationError):
        pipeline.analyze(
            b"not-an-image",
            ItemCategory.BICYCLE,
        )


def test_payload_size_limit(payload):

    config = replace(
        DEFAULT_CONFIG,
        runtime=replace(
            DEFAULT_CONFIG.runtime,
            max_image_bytes=10,
        ),
    )

    pipeline = VIRSPipeline(config=config)

    with pytest.raises(ImageValidationError):
        pipeline.decode_image(payload)


def test_pixel_limit(payload):

    config = replace(
        DEFAULT_CONFIG,
        runtime=replace(
            DEFAULT_CONFIG.runtime,
            max_image_pixels=100,
        ),
    )

    pipeline = VIRSPipeline(config=config)

    with pytest.raises(ImageValidationError):
        pipeline.decode_image(payload)


def test_image_resize(payload):

    config = replace(
        DEFAULT_CONFIG,
        runtime=replace(
            DEFAULT_CONFIG.runtime,
            max_image_dimension=500,
        ),
    )

    pipeline = VIRSPipeline(config=config)

    image, metadata = pipeline.decode_image(payload)

    assert image.size == (500, 500)
    assert metadata.width == 500
    assert metadata.height == 500


def test_duplicate_strategy(components):

    pipeline, strategy, _, _ = components

    with pytest.raises(PipelineError):
        pipeline.register_strategy(strategy)


def test_capacity_exhausted(components, payload):

    pipeline, _, detector, _ = components

    assert pipeline._capacity.acquire(blocking=False)

    try:
        with pytest.raises(PipelineBusyError):
            pipeline.analyze(
                payload,
                ItemCategory.BICYCLE,
            )

        detector.detect.assert_not_called()

    finally:
        pipeline._capacity.release()


def test_capacity_released_after_failure(
    components,
    payload,
    detection,
):

    pipeline, _, detector, _ = components

    detector.detect.side_effect = RuntimeError(
        "Synthetic inference failure"
    )

    with pytest.raises(RuntimeError):
        pipeline.analyze(
            payload,
            ItemCategory.BICYCLE,
        )

    detector.detect.side_effect = None
    detector.detect.return_value = [detection]

    result = pipeline.analyze(
        payload,
        ItemCategory.BICYCLE,
    )

    assert result.status == ProcessingStatus.PROCESSED
