"""
FindWay — Equine Retrieval API contract tests.
"""

import io
from unittest.mock import Mock

import numpy as np
import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from PIL import Image

from app.api.v1.endpoints import equine_retrieval as api

from app.services.horse_retrieval_service import (
    HorseRetrievalResult,
    FROZEN_NAMESPACE,
    ADAPTED_NAMESPACE,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        api.FEATURE_FLAG,
        "1",
    )

    app = FastAPI()

    app.include_router(
        api.router,
        prefix="/api/v1",
    )

    with TestClient(app) as client:
        yield client


@pytest.fixture
def payload():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (100, 100),
    ).save(buffer, format="PNG")

    return buffer.getvalue()


@pytest.fixture
def runtime(monkeypatch):

    runtime = Mock()
    runtime.retrieval_model_signatures = dict(
        api.MODEL_SIGNATURES
    )

    monkeypatch.setattr(
        api,
        "get_horse_runtime",
        lambda: runtime,
    )

    return runtime


def upload(client, payload):

    return client.post(
        "/api/v1/horse/retrieval/m01",
        files={
            "file": (
                "horse.png",
                payload,
                "image/png",
            )
        },
    )


# ============================================================
# FEATURE FLAG
# ============================================================

def test_disabled_endpoint(
    client,
    payload,
    monkeypatch,
):

    monkeypatch.delenv(
        api.FEATURE_FLAG,
        raising=False,
    )

    response = upload(client, payload)

    assert response.status_code == 404


# ============================================================
# SUCCESSFUL RETRIEVAL
# ============================================================

def test_successful_retrieval(
    client,
    payload,
    runtime,
):

    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    runtime.extract_retrieval.return_value = (
        HorseRetrievalResult(
            status="success",
            bbox=(10, 10, 90, 90),
            confidence=0.95,
            embeddings={
                FROZEN_NAMESPACE: vector,
                ADAPTED_NAMESPACE: vector,
            },
        )
    )

    response = upload(client, payload)

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["decision"] == "EMBEDDINGS_ONLY"

    assert set(data["embeddings"]) == {
        FROZEN_NAMESPACE,
        ADAPTED_NAMESPACE,
    }

    assert len(
        data["embeddings"][ADAPTED_NAMESPACE]["vector"]
    ) == 384

    assert data["bbox"]["w"] == 80


def test_no_horse_detected(
    client,
    payload,
    runtime,
):

    runtime.extract_retrieval.return_value = (
        HorseRetrievalResult(
            status="no_horse_detected",
        )
    )

    response = upload(client, payload)

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "no_horse_detected"
    assert data["embeddings"] == {}


# ============================================================
# INVALID INPUT
# ============================================================

def test_invalid_image(client):

    response = upload(
        client,
        b"invalid-image",
    )

    assert response.status_code == 422


def test_empty_image(client):

    response = upload(client, b"")

    assert response.status_code == 422


def test_oversized_payload(
    client,
    payload,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "MAX_IMAGE_BYTES",
        16,
    )

    response = upload(client, payload)

    assert response.status_code == 413


def test_oversized_pixels(
    client,
    payload,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "MAX_IMAGE_PIXELS",
        100,
    )

    response = upload(client, payload)

    assert response.status_code == 413


# ============================================================
# RESOURCE PROTECTION
# ============================================================

def test_busy_runtime(client, payload):

    assert api.RETRIEVAL_GATE.acquire(
        blocking=False
    )

    try:

        response = upload(client, payload)

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"

    finally:
        api.RETRIEVAL_GATE.release()


def test_runtime_unavailable(
    client,
    payload,
    monkeypatch,
):

    def unavailable():

        raise HTTPException(
            status_code=503,
            detail="Horse runtime unavailable",
        )

    monkeypatch.setattr(
        api,
        "get_horse_runtime",
        unavailable,
    )

    response = upload(client, payload)

    assert response.status_code == 503


# ============================================================
# MODEL SIGNATURE COMPATIBILITY
# ============================================================

def test_unverified_model_profile(
    client,
    payload,
    runtime,
):

    runtime.retrieval_model_signatures = None

    response = upload(client, payload)

    assert response.status_code == 503

    runtime.extract_retrieval.assert_not_called()


def test_incompatible_model_signature(
    client,
    payload,
    runtime,
):

    runtime.retrieval_model_signatures = {
        ADAPTED_NAMESPACE: "invalid-signature"
    }

    response = upload(client, payload)

    assert response.status_code == 503

    runtime.extract_retrieval.assert_not_called()
