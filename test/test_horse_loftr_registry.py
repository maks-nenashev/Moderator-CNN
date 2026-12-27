"""
FindWay — Offline LoFTR registry validation.
"""

import pytest
import torch

from app.core import model_registry
from app.core.model_registry import ModelRegistry

from app.services.horse_biometrics_service import (
    HorseBiometricsService,
)


# ============================================================
# ISOLATED REGISTRY FIXTURE
# ============================================================

@pytest.fixture(autouse=True)
def reset_loftr_registry(monkeypatch):

    monkeypatch.setattr(ModelRegistry, "_loftr", None)
    monkeypatch.setattr(ModelRegistry, "_device", "cpu")


@pytest.fixture(autouse=True)
def block_remote_downloads(monkeypatch):

    def blocked(*args, **kwargs):

        pytest.fail(
            "Remote checkpoint loading is forbidden"
        )

    monkeypatch.setattr(
        torch.hub,
        "download_url_to_file",
        blocked,
    )

    monkeypatch.setattr(
        torch.hub,
        "load_state_dict_from_url",
        blocked,
    )


# ============================================================
# MISSING CHECKPOINT — FAIL CLOSED
# ============================================================

def test_missing_loftr_checkpoint(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        model_registry,
        "WEIGHTS_DIR",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError):
        ModelRegistry.get_loftr()

    assert ModelRegistry._loftr is None


# ============================================================
# INVALID CHECKPOINT — FAIL CLOSED
# ============================================================

def test_invalid_loftr_checkpoint(
    tmp_path,
    monkeypatch,
):

    directory = tmp_path / "checkpoints"
    directory.mkdir()

    checkpoint = directory / "loftr_outdoor.ckpt"

    checkpoint.write_bytes(
        b"invalid-loftr-checkpoint"
    )

    monkeypatch.setattr(
        model_registry,
        "WEIGHTS_DIR",
        tmp_path,
    )

    with pytest.raises(
        RuntimeError,
        match="SHA-256 mismatch",
    ):
        ModelRegistry.get_loftr()

    assert ModelRegistry._loftr is None


# ============================================================
# REAL LOCAL CHECKPOINT
# ============================================================

@pytest.mark.skipif(
    not (
        model_registry.WEIGHTS_DIR
        / "checkpoints"
        / "loftr_outdoor.ckpt"
    ).is_file(),
    reason="Private LoFTR checkpoint unavailable",
)
def test_verified_shared_loftr():

    first = ModelRegistry.get_loftr()
    second = ModelRegistry.get_loftr()

    assert first is second
    assert first.training is False

    assert next(
        first.parameters()
    ).device.type == "cpu"

    assert all(
        not param.requires_grad
        for param in first.parameters()
    )

    service_a = HorseBiometricsService(
        match_threshold=14,
    )

    service_b = HorseBiometricsService(
        match_threshold=15,
    )

    assert service_a.matcher is first
    assert service_b.matcher is first

    # Legacy thresholds remain unchanged.
    assert service_a.match_threshold == 14
    assert service_b.match_threshold == 15
