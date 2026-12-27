"""FindWay VIRS — HTTP runtime lifecycle verification."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.items.router as router_module

from app.items.pipeline import VIRSPipeline

from app.items.runtime import (
    RuntimeState,
    VIRSRuntime,
)

from app.items.schemas import (
    AnalyzeResponse,
    ItemCategory,
    ProcessingStatus,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def pipeline():

    instance = VIRSPipeline()

    instance.analyze = Mock(
        return_value=AnalyzeResponse(
            category=ItemCategory.BICYCLE,
            status=ProcessingStatus.NOT_DETECTED,
        )
    )

    return instance


@pytest.fixture
def factory(pipeline):
    return Mock(return_value=pipeline)


@pytest.fixture
def runtime(monkeypatch, factory):

    instance = VIRSRuntime(factory)

    monkeypatch.setattr(
        router_module,
        "_runtime",
        instance,
    )

    return instance


@pytest.fixture
def client(runtime):

    app = FastAPI()

    app.include_router(
        router_module.router,
        prefix="/api/v1",
    )

    with TestClient(app) as test_client:
        yield test_client


def analyze_request(client):

    return client.post(
        "/api/v1/items/analyze",
        data={"category": "bicycle"},
        files={
            "image": (
                "sample.jpg",
                b"synthetic-image-payload",
                "image/jpeg",
            )
        },
    )


# ============================================================
# DIAGNOSTIC ENDPOINTS
# ============================================================

def test_initial_readiness(client, factory):

    response = client.get("/api/v1/items/ready")

    assert response.status_code == 503
    assert response.json()["state"] == "not_initialized"
    assert response.json()["ready"] is False

    factory.assert_not_called()


def test_health_does_not_initialize(client, factory):

    response = client.get("/api/v1/items/health")

    assert response.status_code == 200

    factory.assert_not_called()


def test_metadata_does_not_initialize(client, factory):

    response = client.get("/api/v1/items/meta")

    assert response.status_code == 200

    factory.assert_not_called()


def test_ready_after_initialization(client, runtime):

    runtime.initialize()

    response = client.get("/api/v1/items/ready")

    assert response.status_code == 200
    assert response.json()["state"] == "ready"
    assert response.json()["ready"] is True


def test_readiness_is_not_cached(client):

    response = client.get("/api/v1/items/ready")

    assert response.headers["Cache-Control"] == "no-store"


# ============================================================
# LAZY RUNTIME INITIALIZATION
# ============================================================

def test_first_analyze_initializes_runtime(
    client,
    runtime,
    factory,
):

    response = analyze_request(client)

    assert response.status_code == 200
    assert runtime.snapshot().state == RuntimeState.READY

    factory.assert_called_once_with()


def test_repeated_analyze_reuses_runtime(
    client,
    factory,
):

    assert analyze_request(client).status_code == 200
    assert analyze_request(client).status_code == 200

    factory.assert_called_once_with()


# ============================================================
# FAILURE CONTAINMENT
# ============================================================

def test_initialization_failure_returns_503(
    client,
    factory,
):

    factory.side_effect = RuntimeError(
        "Synthetic model failure"
    )

    response = analyze_request(client)

    assert response.status_code == 503

    assert (
        response.json()["detail"]
        == "virs_initialization_failed"
    )


def test_failed_readiness(client, factory):

    factory.side_effect = RuntimeError("Failure")

    analyze_request(client)

    response = client.get("/api/v1/items/ready")

    assert response.status_code == 503
    assert response.json()["state"] == "failed"
    assert response.json()["ready"] is False


def test_failed_runtime_does_not_retry(client, factory):

    factory.side_effect = RuntimeError("Failure")

    for _ in range(3):
        assert analyze_request(client).status_code == 503

    factory.assert_called_once_with()


def test_health_remains_available_after_failure(
    client,
    factory,
):

    factory.side_effect = RuntimeError("Failure")

    analyze_request(client)

    assert client.get(
        "/api/v1/items/health"
    ).status_code == 200


def test_request_lock_released_after_runtime_failure(
    client,
    factory,
):

    factory.side_effect = RuntimeError("Failure")

    analyze_request(client)

    lock = router_module._request_lock

    assert lock.acquire(blocking=False)

    lock.release()


# ============================================================
# CONCURRENT READINESS
# ============================================================

def test_readiness_during_initialization(
    client,
    factory,
    pipeline,
):

    started = Event()
    release = Event()

    def slow_factory():

        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Test synchronization timeout")

        return pipeline

    factory.side_effect = slow_factory

    with ThreadPoolExecutor(max_workers=2) as executor:

        inference = executor.submit(
            analyze_request,
            client,
        )

        try:
            assert started.wait(timeout=2)

            probe = executor.submit(
                client.get,
                "/api/v1/items/ready",
            )

            response = probe.result(timeout=2)

            assert response.status_code == 503
            assert response.json()["state"] == "initializing"

        finally:
            release.set()

        assert inference.result(timeout=5).status_code == 200

    assert client.get(
        "/api/v1/items/ready"
    ).status_code == 200
