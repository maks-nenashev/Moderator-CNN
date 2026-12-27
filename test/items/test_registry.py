"""
FindWay VIRS — Model Registry tests.

Tests use synthetic local artifacts.
No neural networks or remote repositories are required.
"""

import hashlib
import json

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.items.registry import (
    VIRSModelRegistry,
    ManifestError,
    ModelNotRegisteredError,
    ModelNotReadyError,
    ModelIntegrityError,
    ModelLoadError,
    RegistryError,
)


# ============================================================
# TEST FIXTURE
# ============================================================

@pytest.fixture
def model_environment(tmp_path):

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-model-checkpoint")

    checksum = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    manifest = {
        "manifest_version": "1.0",
        "system": "FindWay VIRS",
        "offline_mode": True,
        "models": {
            "test_model": {
                "version": "1.0.0",
                "framework": "test",
                "architecture": "test_model",
                "task": "test",
                "path": "model.pt",
                "sha256": checksum,
                "status": "ready",
            }
        },
    }

    manifest_path = tmp_path / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return manifest_path, manifest, checkpoint


def save_manifest(path, manifest):

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


# ============================================================
# MANIFEST TESTS
# ============================================================

def test_valid_manifest(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    assert registry.status()["registered_models"] == [
        "test_model"
    ]


def test_missing_manifest(tmp_path):

    with pytest.raises(ManifestError):
        VIRSModelRegistry(
            manifest_path=tmp_path / "missing.json"
        )


def test_invalid_manifest_version(model_environment):

    path, manifest, _ = model_environment

    manifest["manifest_version"] = "99.0"

    save_manifest(path, manifest)

    with pytest.raises(ManifestError):
        VIRSModelRegistry(manifest_path=path)


def test_unknown_model(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ModelNotRegisteredError):
        registry.resolve_artifact("unknown_model")


# ============================================================
# ARTIFACT VALIDATION TESTS
# ============================================================

def test_valid_artifact(model_environment):

    path, _, checkpoint = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    artifact = registry.resolve_artifact("test_model")

    assert artifact.path == checkpoint
    assert artifact.version == "1.0.0"


def test_pending_model(model_environment):

    path, manifest, _ = model_environment

    manifest["models"]["test_model"]["status"] = "pending"

    save_manifest(path, manifest)

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ModelNotReadyError):
        registry.resolve_artifact("test_model")


def test_missing_checkpoint(model_environment):

    path, _, checkpoint = model_environment

    checkpoint.unlink()

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ModelNotReadyError):
        registry.resolve_artifact("test_model")


def test_checksum_mismatch(model_environment):

    path, _, checkpoint = model_environment

    checkpoint.write_bytes(b"corrupted-checkpoint")

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ModelIntegrityError):
        registry.resolve_artifact("test_model")


def test_path_traversal_rejected(model_environment):

    path, manifest, _ = model_environment

    manifest["models"]["test_model"]["path"] = "../model.pt"

    save_manifest(path, manifest)

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ManifestError):
        registry.resolve_artifact("test_model")


def test_absolute_path_rejected(model_environment):

    path, manifest, checkpoint = model_environment

    manifest["models"]["test_model"]["path"] = str(checkpoint)

    save_manifest(path, manifest)

    registry = VIRSModelRegistry(manifest_path=path)

    with pytest.raises(ManifestError):
        registry.resolve_artifact("test_model")


# ============================================================
# MODEL LIFECYCLE TESTS
# ============================================================

def test_lazy_initialization(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    calls = []

    def loader(artifact):
        calls.append(artifact.model_id)
        return object()

    registry.register_loader("test_model", loader)

    assert calls == []

    registry.get_model("test_model")

    assert calls == ["test_model"]


def test_model_cached(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    registry.register_loader(
        "test_model",
        lambda artifact: object(),
    )

    first = registry.get_model("test_model")
    second = registry.get_model("test_model")

    assert first is second


def test_duplicate_loader_rejected(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    loader = lambda artifact: object()

    registry.register_loader("test_model", loader)

    with pytest.raises(RegistryError):
        registry.register_loader("test_model", loader)


def test_failed_initialization_not_cached(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    def failing_loader(artifact):
        raise RuntimeError("Synthetic failure")

    registry.register_loader(
        "test_model",
        failing_loader,
    )

    with pytest.raises(ModelLoadError):
        registry.get_model("test_model")

    assert registry.status()["loaded_models"] == []


def test_thread_safe_initialization(model_environment):

    path, _, _ = model_environment

    registry = VIRSModelRegistry(manifest_path=path)

    calls = []

    def loader(artifact):
        calls.append(artifact.model_id)
        return object()

    registry.register_loader("test_model", loader)

    with ThreadPoolExecutor(max_workers=8) as executor:

        results = list(
            executor.map(
                lambda _: registry.get_model("test_model"),
                range(32),
            )
        )

    assert len(calls) == 1

    assert all(
        model is results[0]
        for model in results
    )
