"""
FindWay — Equine M01 model lifecycle tests.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.core.model_registry import ModelRegistry
from app.services import horse_metric_adapter


# ============================================================
# ISOLATED REGISTRY FIXTURE
# ============================================================

@pytest.fixture(autouse=True)
def reset_metric_registry(monkeypatch):

    monkeypatch.setattr(
        ModelRegistry,
        "_equine_metric_adapter",
        None,
    )


# ============================================================
# INSTANCE CACHING
# ============================================================

def test_adapter_loaded_once(monkeypatch):

    instance = object()
    calls = []

    def loader():
        calls.append(1)
        return instance

    monkeypatch.setattr(
        horse_metric_adapter,
        "load_equine_metric_adapter",
        loader,
    )

    first = ModelRegistry.get_equine_metric_adapter()
    second = ModelRegistry.get_equine_metric_adapter()

    assert first is second
    assert first is instance
    assert len(calls) == 1


# ============================================================
# CONCURRENT INITIALIZATION
# ============================================================

def test_concurrent_initialization(monkeypatch):

    instance = object()
    calls = []

    def loader():
        calls.append(1)
        time.sleep(0.02)
        return instance

    monkeypatch.setattr(
        horse_metric_adapter,
        "load_equine_metric_adapter",
        loader,
    )

    with ThreadPoolExecutor(max_workers=8) as executor:

        results = list(
            executor.map(
                lambda _: ModelRegistry.get_equine_metric_adapter(),
                range(32),
            )
        )

    assert all(
        result is instance
        for result in results
    )

    assert len(calls) == 1


# ============================================================
# FAILURE ISOLATION AND RECOVERY
# ============================================================

def test_failed_initialization_not_cached(monkeypatch):

    def failed_loader():
        raise RuntimeError("Checkpoint unavailable")

    monkeypatch.setattr(
        horse_metric_adapter,
        "load_equine_metric_adapter",
        failed_loader,
    )

    with pytest.raises(RuntimeError):
        ModelRegistry.get_equine_metric_adapter()

    assert ModelRegistry._equine_metric_adapter is None

    instance = object()

    monkeypatch.setattr(
        horse_metric_adapter,
        "load_equine_metric_adapter",
        lambda: instance,
    )

    assert (
        ModelRegistry.get_equine_metric_adapter()
        is instance
    )


# ============================================================
# REAL PRODUCTION INTEGRATION
# ============================================================

@pytest.mark.skipif(
    not horse_metric_adapter.DEFAULT_CHECKPOINT.is_file(),
    reason="Private production checkpoint unavailable",
)
def test_real_adapter_registry():

    adapter = ModelRegistry.get_equine_metric_adapter()

    assert isinstance(
        adapter,
        horse_metric_adapter.EquineMetricAdapter,
    )

    assert adapter.training is False

    assert next(
        adapter.parameters()
    ).device.type == "cpu"

    assert (
        ModelRegistry.get_equine_metric_adapter()
        is adapter
    )
