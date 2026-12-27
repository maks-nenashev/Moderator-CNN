"""FindWay VIRS — HTTP contract tests.

Tests the transport layer independently of model inference.
"""

import json
from unittest.mock import Mock

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.items.config as config_module
import app.items.router as router_module

from app.items.config import (
    DEFAULT_CONFIG,
    SYSTEM_VERSION,
)
from app.items.pipeline import (
    ImageValidationError,
    PipelineBusyError,
)
from app.items.schemas import (
    AnalyzeResponse,
    ItemCategory,
    ProcessingStatus,
    VerifyPairResponse,
)


BASE_URL = "/api/v1/items"

IMAGE_BYTES = b"test-image-payload"


# ==========================================================
# Fixtures
# ==========================================================

@pytest.fixture
def pipeline(monkeypatch):
    """Replace real inference with a deterministic pipeline."""

    mock = Mock()

    mock.analyze.return_value = AnalyzeResponse(
        system_version=SYSTEM_VERSION,
        category=ItemCategory.BICYCLE,
        status=ProcessingStatus.NOT_DETECTED,
        warnings=["bicycle_not_detected"],
    )

    mock.verify_pair.return_value = VerifyPairResponse(
        system_version=SYSTEM_VERSION,
        category=ItemCategory.BICYCLE,
        status=ProcessingStatus.INSUFFICIENT_EVIDENCE,
        warnings=["geometric_consistency_not_established"],
    )

    monkeypatch.setattr(
        router_module,
        "get_pipeline",
        lambda: mock,
    )

    return mock


@pytest.fixture
def client(pipeline):
    """Create an isolated FastAPI application."""

    app = FastAPI()

    app.include_router(
        router_module.router,
        prefix="/api/v1",
    )

    with TestClient(app) as test_client:
        yield test_client


def analyze_request(
    client,
    payload=IMAGE_BYTES,
    category="bicycle",
):
    return client.post(
        f"{BASE_URL}/analyze",
        data={"category": category},
        files={
            "image": (
                "sample.jpg",
                payload,
                "image/jpeg",
            )
        },
    )


def pair_request(
    client,
    payload_a=IMAGE_BYTES,
    payload_b=IMAGE_BYTES,
    category="bicycle",
):
    return client.post(
        f"{BASE_URL}/verify-pair",
        data={"category": category},
        files={
            "image_a": (
                "query.jpg",
                payload_a,
                "image/jpeg",
            ),
            "image_b": (
                "candidate.jpg",
                payload_b,
                "image/jpeg",
            ),
        },
    )


# ==========================================================
# Service diagnostics
# ==========================================================

def test_health(client, pipeline):
    response = client.get(f"{BASE_URL}/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    pipeline.analyze.assert_not_called()
    pipeline.verify_pair.assert_not_called()


def test_metadata(client):
    response = client.get(f"{BASE_URL}/meta")

    assert response.status_code == 200

    payload = response.json()

    assert payload["system_version"] == SYSTEM_VERSION
    assert payload["embedding_dimensions"] == 384
    assert payload["supported_categories"] == list(config_module.CATEGORY_CONFIGS)
    assert payload["offline_mode"] is True
    assert payload["identity_matching_enabled"] is False
    assert payload["feature_spaces"]["bicycle"] == {
        "namespace": DEFAULT_CONFIG.bicycle.feature_namespace,
        "dimensions": 384,
        "match_min_similarity": DEFAULT_CONFIG.bicycle.match_min_similarity,
    }
    assert payload["feature_namespace"] == DEFAULT_CONFIG.bicycle.feature_namespace



def test_weight_update_invalidates_old_feature_space_and_calibration(tmp_path, monkeypatch):
    manifest = json.loads(config_module.MANIFEST_PATH.read_text())
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(config_module, "MANIFEST_PATH", path)

    path.write_text(json.dumps(manifest))
    base = config_module._base_config
    initial = config_module._resolve_feature_space(base).bicycle

    model_id = base.embedding.projection_model_id or base.embedding.model_id
    previous_sha = manifest["models"][model_id]["sha256"]
    manifest["models"][model_id]["sha256"] = (
        "0" * 64 if previous_sha != "0" * 64 else "1" * 64
    )
    path.write_text(json.dumps(manifest))
    updated = config_module._resolve_feature_space(base).bicycle

    assert updated.feature_namespace != initial.feature_namespace
    assert updated.match_min_similarity is None

    manifest["calibration"] = {
        "bicycle": {
            "namespace": updated.feature_namespace,
            "match_min_similarity": 0.59,
        }
    }
    path.write_text(json.dumps(manifest))
    calibrated = config_module._resolve_feature_space(base).bicycle
    assert calibrated.feature_namespace == updated.feature_namespace
    assert calibrated.match_min_similarity == 0.59


def test_openapi_contract(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert "get" in paths[f"{BASE_URL}/health"]
    assert "get" in paths[f"{BASE_URL}/meta"]
    assert "post" in paths[f"{BASE_URL}/analyze"]
    assert "post" in paths[f"{BASE_URL}/verify-pair"]


# ==========================================================
# Analyze endpoint
# ==========================================================

def test_analyze_success(client, pipeline):
    response = analyze_request(client)

    assert response.status_code == 200
    assert response.json()["status"] == "not_detected"

    pipeline.analyze.assert_called_once_with(
        IMAGE_BYTES,
        ItemCategory.BICYCLE,
    )


def test_analyze_missing_image(client, pipeline):
    response = client.post(
        f"{BASE_URL}/analyze",
        data={"category": "bicycle"},
    )

    assert response.status_code == 422

    pipeline.analyze.assert_not_called()


def test_analyze_missing_category(client, pipeline):
    response = client.post(
        f"{BASE_URL}/analyze",
        files={
            "image": (
                "sample.jpg",
                IMAGE_BYTES,
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 422

    pipeline.analyze.assert_not_called()


def test_analyze_unknown_category(client, pipeline):
    response = analyze_request(
        client,
        category="unknown",
    )

    assert response.status_code == 422

    pipeline.analyze.assert_not_called()


def test_analyze_unsupported_category(client, pipeline):
    response = analyze_request(
        client,
        category="car",
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "unsupported_category"

    pipeline.analyze.assert_not_called()


def test_analyze_empty_image(client, pipeline):
    response = analyze_request(client, payload=b"")

    assert response.status_code == 422
    assert response.json()["detail"] == "empty_image_payload"

    pipeline.analyze.assert_not_called()


def test_analyze_oversized_image(client, pipeline):
    limit = DEFAULT_CONFIG.runtime.max_image_bytes

    response = analyze_request(
        client,
        payload=b"x" * (limit + 1),
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "image_payload_too_large"

    pipeline.analyze.assert_not_called()


def test_analyze_invalid_image(client, pipeline):
    pipeline.analyze.side_effect = ImageValidationError(
        "Invalid image"
    )

    response = analyze_request(client)

    assert response.status_code == 422
    assert response.json()["detail"] == "invalid_image"


def test_analyze_pipeline_busy(client, pipeline):
    pipeline.analyze.side_effect = PipelineBusyError(
        "Pipeline busy"
    )

    response = analyze_request(client)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["detail"] == "virs_capacity_exceeded"


# ==========================================================
# Pair verification endpoint
# ==========================================================

def test_verify_pair_success(client, pipeline):
    response = pair_request(
        client,
        payload_a=b"query-image",
        payload_b=b"candidate-image",
    )

    assert response.status_code == 200

    assert (
        response.json()["status"]
        == "insufficient_evidence"
    )

    pipeline.verify_pair.assert_called_once_with(
        b"query-image",
        b"candidate-image",
        ItemCategory.BICYCLE,
    )


def test_verify_pair_missing_candidate(client, pipeline):
    response = client.post(
        f"{BASE_URL}/verify-pair",
        data={"category": "bicycle"},
        files={
            "image_a": (
                "query.jpg",
                IMAGE_BYTES,
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 422

    pipeline.verify_pair.assert_not_called()


def test_verify_pair_empty_candidate(client, pipeline):
    response = pair_request(
        client,
        payload_b=b"",
    )

    assert response.status_code == 422

    pipeline.verify_pair.assert_not_called()


def test_verify_pair_oversized_candidate(client, pipeline):
    limit = DEFAULT_CONFIG.runtime.max_image_bytes

    response = pair_request(
        client,
        payload_b=b"x" * (limit + 1),
    )

    assert response.status_code == 413

    pipeline.verify_pair.assert_not_called()


def test_verify_pair_unsupported_category(client, pipeline):
    response = pair_request(
        client,
        category="car",
    )

    assert response.status_code == 422

    pipeline.verify_pair.assert_not_called()


def test_verify_pair_invalid_image(client, pipeline):
    pipeline.verify_pair.side_effect = ImageValidationError(
        "Invalid candidate"
    )

    response = pair_request(client)

    assert response.status_code == 422
    assert response.json()["detail"] == "invalid_image"


def test_verify_pair_pipeline_busy(client, pipeline):
    pipeline.verify_pair.side_effect = PipelineBusyError(
        "Pipeline busy"
    )

    response = pair_request(client)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"


# ==========================================================
# Shared inference admission control
# ==========================================================

def test_analyze_rejects_concurrent_request(client, pipeline):
    lock = router_module._request_lock

    assert lock.acquire(blocking=False)

    try:
        response = analyze_request(client)

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"

        pipeline.analyze.assert_not_called()

    finally:
        lock.release()


def test_pair_rejects_concurrent_request(client, pipeline):
    lock = router_module._request_lock

    assert lock.acquire(blocking=False)

    try:
        response = pair_request(client)

        assert response.status_code == 503

        pipeline.verify_pair.assert_not_called()

    finally:
        lock.release()


def test_request_slot_released_after_validation_error(
    client,
    pipeline,
):
    failed = analyze_request(client, payload=b"")

    assert failed.status_code == 422

    recovered = analyze_request(client)

    assert recovered.status_code == 200


def test_request_slot_released_after_inference_error(
    client,
    pipeline,
):
    pipeline.analyze.side_effect = ImageValidationError(
        "Invalid image"
    )

    failed = analyze_request(client)

    assert failed.status_code == 422

    pipeline.analyze.side_effect = None

    recovered = analyze_request(client)

    assert recovered.status_code == 200


def test_pair_failure_does_not_block_analyze(client, pipeline):
    pipeline.verify_pair.side_effect = PipelineBusyError(
        "Pipeline busy"
    )

    failed = pair_request(client)

    assert failed.status_code == 503

    recovered = analyze_request(client)

    assert recovered.status_code == 200


def test_motorcycle_metadata_and_routing(client, pipeline, monkeypatch):
    from dataclasses import replace
    from app.items.config import MotorcycleConfig

    settings = MotorcycleConfig(feature_namespace="virs.motorcycle.global.v1.test")
    config = replace(DEFAULT_CONFIG, motorcycle=settings)
    monkeypatch.setattr(router_module, "CATEGORY_CONFIGS", {
        "bicycle": DEFAULT_CONFIG, "motorcycle": config,
    })
    metadata = client.get(f"{BASE_URL}/meta").json()
    assert metadata["feature_spaces"]["motorcycle"] == {
        "namespace": settings.feature_namespace,
        "dimensions": 384,
        "match_min_similarity": None,
    }
    assert metadata["feature_namespace"] == DEFAULT_CONFIG.bicycle.feature_namespace
    pipeline.analyze.return_value = AnalyzeResponse(
        category=ItemCategory.MOTORCYCLE, status=ProcessingStatus.NOT_DETECTED,
    )
    response = analyze_request(client, category="motorcycle")
    assert response.status_code == 200
    assert response.json()["category"] == "motorcycle"
    pipeline.analyze.assert_called_once_with(IMAGE_BYTES, ItemCategory.MOTORCYCLE)
    pipeline.verify_pair.return_value = VerifyPairResponse(
        category=ItemCategory.MOTORCYCLE, status=ProcessingStatus.INSUFFICIENT_EVIDENCE,
    )
    response = pair_request(client, category="motorcycle")
    assert response.status_code == 200
    assert response.json()["category"] == "motorcycle"


def test_motorcycle_fingerprint_does_not_change_bicycle(tmp_path, monkeypatch):
    from app.items.config import VIRSConfig, MotorcycleConfig, EmbeddingConfig
    manifest = json.loads(config_module.MANIFEST_PATH.read_text())
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(config_module, "MANIFEST_PATH", path)
    manifest["models"]["findway_motorcycle_reid_v1"] = {
        "sha256": "a" * 64, "version": "1.0.0",
    }
    path.write_text(json.dumps(manifest))
    bicycle = config_module._resolve_feature_space(config_module._base_config).bicycle
    motorcycle_base = VIRSConfig(
        embedding=EmbeddingConfig(projection_model_id="findway_motorcycle_reid_v1"),
        motorcycle=MotorcycleConfig(),
    )
    initial = config_module._resolve_feature_space(motorcycle_base, "motorcycle").motorcycle
    assert initial.match_min_similarity is None
    assert initial.feature_namespace.startswith("virs.motorcycle.global.v1.")
    manifest["models"]["findway_motorcycle_reid_v1"]["sha256"] = "b" * 64
    path.write_text(json.dumps(manifest))
    updated = config_module._resolve_feature_space(motorcycle_base, "motorcycle").motorcycle
    assert updated.feature_namespace != initial.feature_namespace
    assert config_module._resolve_feature_space(config_module._base_config).bicycle == bicycle
    manifest.setdefault("calibration", {})["motorcycle"] = {
        "namespace": updated.feature_namespace, "match_min_similarity": 0.69,
    }
    path.write_text(json.dumps(manifest))
    assert config_module._resolve_feature_space(motorcycle_base, "motorcycle").motorcycle.match_min_similarity == 0.69
