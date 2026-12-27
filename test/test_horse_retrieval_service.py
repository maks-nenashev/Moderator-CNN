"""
FindWay — Horse Retrieval Service unit tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from PIL import Image

from app.services.horse_metric_adapter import (
    EquineMetricAdapter,
)

from app.services.horse_retrieval_service import (
    HorseRetrievalService,
    HorseRetrievalError,
    FROZEN_NAMESPACE,
    ADAPTED_NAMESPACE,
)


# ============================================================
# TEST FIXTURES
# ============================================================

def make_box(coords, confidence):

    return SimpleNamespace(
        xyxy=torch.tensor([coords]),
        conf=torch.tensor([confidence]),
    )


@pytest.fixture
def image():
    return Image.new("RGB", (200, 200))


@pytest.fixture
def components():

    detector = Mock()

    detector.return_value = [
        SimpleNamespace(
            boxes=[
                make_box(
                    [20, 30, 180, 170],
                    0.95,
                )
            ]
        )
    ]

    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    embedder = Mock(return_value=vector)

    adapter = EquineMetricAdapter().eval()

    service = HorseRetrievalService(
        detector=detector,
        embedder=embedder,
        adapter=adapter,
    )

    return service, detector, embedder


# ============================================================
# SUCCESSFUL EXTRACTION
# ============================================================

def test_successful_extraction(image, components):

    service, _, _ = components

    result = service.extract(image)

    assert result.status == "success"
    assert result.bbox == (20, 30, 180, 170)

    assert set(result.embeddings) == {
        FROZEN_NAMESPACE,
        ADAPTED_NAMESPACE,
    }

    assert all(
        vector.shape == (384,)
        for vector in result.embeddings.values()
    )


def test_full_roi_without_tight_crop(image, components):

    service, _, embedder = components

    service.extract(image)

    crop = embedder.call_args.args[0]

    assert crop.size == (160, 140)


def test_detector_confidence_contract(image, components):

    service, detector, _ = components

    service.extract(image)

    assert detector.call_args.kwargs["conf"] == 0.50


def test_single_backbone_extraction(image, components):

    service, _, embedder = components

    service.extract(image)

    assert embedder.call_count == 1


# ============================================================
# DETECTOR EDGE CASES
# ============================================================

def test_no_horse_detected(image, components):

    service, detector, embedder = components

    detector.return_value = [
        SimpleNamespace(boxes=[])
    ]

    result = service.extract(image)

    assert result.status == "no_horse_detected"
    assert result.embeddings == {}

    embedder.assert_not_called()


def test_low_confidence_detection(image, components):

    service, detector, embedder = components

    detector.return_value = [
        SimpleNamespace(
            boxes=[
                make_box([10, 10, 100, 100], 0.30)
            ]
        )
    ]

    result = service.extract(image)

    assert result.status == "no_horse_detected"

    embedder.assert_not_called()


def test_highest_confidence_detection(image, components):

    service, detector, _ = components

    detector.return_value = [
        SimpleNamespace(
            boxes=[
                make_box([10, 10, 50, 50], 0.60),
                make_box([20, 30, 180, 170], 0.95),
            ]
        )
    ]

    result = service.extract(image)

    assert result.bbox == (20, 30, 180, 170)


def test_bbox_clipping(image, components):

    service, detector, embedder = components

    detector.return_value = [
        SimpleNamespace(
            boxes=[
                make_box([-10, -20, 220, 230], 0.95)
            ]
        )
    ]

    result = service.extract(image)

    assert result.bbox == (0, 0, 200, 200)

    assert embedder.call_args.args[0].size == (200, 200)


def test_invalid_roi(image, components):

    service, detector, _ = components

    detector.return_value = [
        SimpleNamespace(
            boxes=[
                make_box([100, 100, 50, 50], 0.95)
            ]
        )
    ]

    with pytest.raises(HorseRetrievalError):
        service.extract(image)


# ============================================================
# EMBEDDING INTEGRITY
# ============================================================

def test_invalid_embedding_dimension(image, components):

    service, _, embedder = components

    embedder.return_value = np.ones(
        768,
        dtype=np.float32,
    )

    with pytest.raises(HorseRetrievalError):
        service.extract(image)


def test_invalid_embedding_normalization(image, components):

    service, _, embedder = components

    embedder.return_value = np.ones(
        384,
        dtype=np.float32,
    )

    with pytest.raises(HorseRetrievalError):
        service.extract(image)
