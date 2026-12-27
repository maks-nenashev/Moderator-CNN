"""
FindWay — Shared Equine Runtime tests.
"""

import time

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from PIL import Image

from app.core.model_registry import ModelRegistry

from app.services.horse_cascade_service import (
    HorseCascadeService,
    serialize_horse_inference,
)

from app.services.horse_metric_adapter import (
    EquineMetricAdapter,
)


# ============================================================
# MOCK LEGACY SERVICE
# ============================================================

@pytest.fixture
def legacy_service():

    service = HorseCascadeService.__new__(
        HorseCascadeService
    )

    box = SimpleNamespace(
        xyxy=torch.tensor([[10, 10, 90, 90]]),
        conf=torch.tensor([0.95]),
    )

    detector = Mock(
        return_value=[
            SimpleNamespace(boxes=[box])
        ]
    )

    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    embedder = Mock(return_value=vector)

    service.pipeline = SimpleNamespace(
        detector=detector
    )

    service.vector_service = SimpleNamespace(
        extract_embedding=embedder
    )

    service.gallery_index = []
    service._retrieval_service = None

    return service


# ============================================================
# MODEL INSTANCE REUSE
# ============================================================

def test_shared_detector_and_embedder(
    legacy_service,
    monkeypatch,
):

    adapter = EquineMetricAdapter().eval()

    monkeypatch.setattr(
        ModelRegistry,
        "get_equine_metric_adapter",
        lambda: adapter,
    )

    image = Image.new("RGB", (100, 100))

    result = legacy_service.extract_retrieval(image)

    assert result.status == "success"

    retrieval = legacy_service._retrieval_service

    assert (
        retrieval.detector
        is legacy_service.pipeline.detector
    )

    assert (
        retrieval.embedder
        is legacy_service.vector_service.extract_embedding
    )

    assert retrieval.adapter is adapter


def test_retrieval_initialized_once(
    legacy_service,
    monkeypatch,
):

    adapter = EquineMetricAdapter().eval()
    loader = Mock(return_value=adapter)

    monkeypatch.setattr(
        ModelRegistry,
        "get_equine_metric_adapter",
        loader,
    )

    image = Image.new("RGB", (100, 100))

    legacy_service.extract_retrieval(image)

    first = legacy_service._retrieval_service

    legacy_service.extract_retrieval(image)

    assert legacy_service._retrieval_service is first
    assert loader.call_count == 1

    # Retrieval must not modify the legacy gallery.
    assert legacy_service.gallery_index == []


# ============================================================
# INITIALIZATION FAILURE
# ============================================================

def test_adapter_failure_not_cached(
    legacy_service,
    monkeypatch,
):

    def failed_loader():
        raise RuntimeError("Adapter unavailable")

    monkeypatch.setattr(
        ModelRegistry,
        "get_equine_metric_adapter",
        failed_loader,
    )

    image = Image.new("RGB", (100, 100))

    with pytest.raises(RuntimeError):
        legacy_service.extract_retrieval(image)

    assert legacy_service._retrieval_service is None


# ============================================================
# CONCURRENT ACCESS SERIALIZATION
# ============================================================

def test_shared_inference_lock():

    active = 0
    peak = 0

    @serialize_horse_inference
    def inference(_):

        nonlocal active, peak

        active += 1
        peak = max(peak, active)

        time.sleep(0.005)

        active -= 1

    with ThreadPoolExecutor(max_workers=8) as executor:

        list(
            executor.map(inference, range(16))
        )

    assert peak == 1
