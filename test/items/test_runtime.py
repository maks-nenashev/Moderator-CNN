"""FindWay VIRS — Runtime lifecycle tests.

Tests use empty pipeline instances.
No neural network checkpoints are loaded.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from app.items.pipeline import VIRSPipeline

from app.items.runtime import (
    RuntimeState,
    RuntimeUnavailableError,
    VIRSRuntime,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def pipeline():
    return VIRSPipeline()


@pytest.fixture
def factory(pipeline):
    return Mock(return_value=pipeline)


@pytest.fixture
def runtime(factory):
    return VIRSRuntime(factory)


# ============================================================
# INITIAL STATE
# ============================================================

def test_initial_state(runtime):

    snapshot = runtime.snapshot()

    assert snapshot.state == RuntimeState.NOT_INITIALIZED
    assert snapshot.ready is False
    assert snapshot.initialization_ms is None
    assert snapshot.error_code is None


def test_snapshot_does_not_initialize(runtime, factory):

    for _ in range(10):
        runtime.snapshot()

    factory.assert_not_called()


def test_pipeline_unavailable_before_initialization(
    runtime,
    factory,
):

    with pytest.raises(RuntimeUnavailableError):
        runtime.get_pipeline()

    factory.assert_not_called()


def test_invalid_factory_rejected():

    with pytest.raises(TypeError):
        VIRSRuntime(None)


# ============================================================
# SUCCESSFUL INITIALIZATION
# ============================================================

def test_successful_initialization(runtime, pipeline):

    result = runtime.initialize()

    assert result is pipeline

    snapshot = runtime.snapshot()

    assert snapshot.state == RuntimeState.READY
    assert snapshot.ready is True
    assert snapshot.initialization_ms >= 0
    assert snapshot.error_code is None


def test_initialized_pipeline_is_cached(runtime, factory):

    first = runtime.initialize()
    second = runtime.initialize()

    assert first is second

    factory.assert_called_once_with()


def test_ready_pipeline_access(runtime, pipeline):

    runtime.initialize()

    assert runtime.get_pipeline() is pipeline


def test_snapshot_serialization(runtime):

    runtime.initialize()

    payload = runtime.snapshot().to_dict()

    assert payload["state"] == "ready"
    assert payload["ready"] is True
    assert payload["error_code"] is None


# ============================================================
# FAILURE CONTAINMENT
# ============================================================

def test_initialization_failure():

    factory = Mock(
        side_effect=RuntimeError("Synthetic failure")
    )

    runtime = VIRSRuntime(factory)

    with pytest.raises(RuntimeUnavailableError):
        runtime.initialize()

    snapshot = runtime.snapshot()

    assert snapshot.state == RuntimeState.FAILED
    assert snapshot.ready is False
    assert snapshot.initialization_ms >= 0

    assert (
        snapshot.error_code
        == "virs_initialization_failed"
    )


def test_failed_runtime_does_not_retry_automatically():

    factory = Mock(
        side_effect=RuntimeError("Synthetic failure")
    )

    runtime = VIRSRuntime(factory)

    for _ in range(3):

        with pytest.raises(RuntimeUnavailableError):
            runtime.initialize()

    factory.assert_called_once_with()


def test_failed_runtime_has_no_pipeline():

    runtime = VIRSRuntime(
        Mock(side_effect=RuntimeError("Failure"))
    )

    with pytest.raises(RuntimeUnavailableError):
        runtime.initialize()

    with pytest.raises(RuntimeUnavailableError):
        runtime.get_pipeline()


def test_invalid_pipeline_rejected():

    runtime = VIRSRuntime(
        Mock(return_value=None)
    )

    with pytest.raises(RuntimeUnavailableError):
        runtime.initialize()

    assert runtime.snapshot().state == RuntimeState.FAILED


# ============================================================
# CONCURRENT INITIALIZATION
# ============================================================

def test_readiness_during_initialization(pipeline):

    started = Event()
    release = Event()

    def slow_factory():

        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Test synchronization timeout")

        return pipeline

    runtime = VIRSRuntime(slow_factory)

    with ThreadPoolExecutor(max_workers=2) as executor:

        initialization = executor.submit(
            runtime.initialize
        )

        try:
            assert started.wait(timeout=2)

            # Snapshot must not wait for model initialization.
            snapshot_future = executor.submit(
                runtime.snapshot
            )

            snapshot = snapshot_future.result(
                timeout=1
            )

            assert (
                snapshot.state
                == RuntimeState.INITIALIZING
            )

            assert snapshot.ready is False

        finally:
            release.set()

        assert initialization.result(timeout=5) is pipeline

    assert runtime.snapshot().ready is True


def test_concurrent_initialization_rejected(pipeline):

    started = Event()
    release = Event()

    def slow_factory():

        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Test synchronization timeout")

        return pipeline

    factory = Mock(side_effect=slow_factory)

    runtime = VIRSRuntime(factory)

    with ThreadPoolExecutor(max_workers=2) as executor:

        initialization = executor.submit(
            runtime.initialize
        )

        try:
            assert started.wait(timeout=2)

            competing = executor.submit(
                runtime.initialize
            )

            with pytest.raises(
                RuntimeUnavailableError,
                match="virs_initializing",
            ):
                competing.result(timeout=1)

            factory.assert_called_once_with()

        finally:
            release.set()

        assert initialization.result(timeout=5) is pipeline


def test_pipeline_unavailable_during_initialization(
    pipeline,
):

    started = Event()
    release = Event()

    def slow_factory():

        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Test synchronization timeout")

        return pipeline

    runtime = VIRSRuntime(slow_factory)

    with ThreadPoolExecutor(max_workers=2) as executor:

        initialization = executor.submit(
            runtime.initialize
        )

        try:
            assert started.wait(timeout=2)

            access = executor.submit(
                runtime.get_pipeline
            )

            with pytest.raises(RuntimeUnavailableError):
                access.result(timeout=1)

        finally:
            release.set()

        initialization.result(timeout=5)

    assert runtime.get_pipeline() is pipeline
