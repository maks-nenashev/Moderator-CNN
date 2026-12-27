"""
FindWay — Equine Metric Adapter M01.

Unit, integrity and numerical regression tests.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from app.services.horse_metric_adapter import (
    DEFAULT_CHECKPOINT,
    EquineMetricAdapter,
    MetricAdapterInputError,
    MetricAdapterIntegrityError,
    load_equine_metric_adapter,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def model():
    return EquineMetricAdapter().eval()


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def test_parameter_count(model):
    assert sum(
        p.numel() for p in model.parameters()
    ) == 24576


def test_output_shape(model):
    result = model(torch.randn(4, 384))

    assert result.shape == (4, 384)
    assert result.dtype == torch.float32


def test_l2_normalization(model):
    result = model(torch.randn(8, 384))

    torch.testing.assert_close(
        result.norm(dim=1),
        torch.ones(8),
        atol=2e-6,
        rtol=0,
    )


def test_deterministic_inference(model):
    vector = torch.randn(1, 384)

    assert torch.equal(
        model(vector),
        model(vector),
    )


def test_single_embedding(model):
    vector = np.ones(384, dtype=np.float32)

    result = model.adapt_embedding(vector)

    assert result.shape == (384,)
    assert result.dtype == np.float32

    assert np.isclose(
        np.linalg.norm(result),
        1.0,
        atol=2e-6,
        rtol=0,
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "invalid",
    [
        torch.zeros(1, 384),
        torch.empty(0, 384),
        torch.randn(1, 768),
        torch.randn(384),
        torch.full((1, 384), float("nan")),
        torch.full((1, 384), float("inf")),
    ],
    ids=[
        "zero-vector",
        "empty-batch",
        "incorrect-dimension",
        "incorrect-rank",
        "nan",
        "inf",
    ],
)
def test_invalid_embedding(model, invalid):

    with pytest.raises(MetricAdapterInputError):
        model(invalid)


def test_invalid_single_embedding(model):

    with pytest.raises(MetricAdapterInputError):
        model.adapt_embedding(
            np.ones(768, dtype=np.float32)
        )


# ============================================================
# CHECKPOINT SECURITY
# ============================================================

def test_missing_checkpoint(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_equine_metric_adapter(
            tmp_path / "missing.pt"
        )


def test_corrupted_checkpoint(tmp_path):

    path = tmp_path / "corrupted.pt"
    path.write_bytes(b"invalid-checkpoint")

    with pytest.raises(MetricAdapterIntegrityError):
        load_equine_metric_adapter(path)


def test_oversized_checkpoint(tmp_path):

    path = tmp_path / "oversized.pt"
    path.write_bytes(b"0" * (1024 * 1024 + 1))

    with pytest.raises(MetricAdapterIntegrityError):
        load_equine_metric_adapter(path)


# ============================================================
# PRODUCTION CHECKPOINT AND OFFLINE LOADING
# ============================================================

@pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.is_file(),
    reason="Private production checkpoint unavailable",
)
def test_production_checkpoint(monkeypatch):

    def reject_remote_loading(*args, **kwargs):
        pytest.fail("Remote model loading is forbidden")

    monkeypatch.setattr(
        torch.hub,
        "load",
        reject_remote_loading,
    )

    monkeypatch.setattr(
        torch.hub,
        "load_state_dict_from_url",
        reject_remote_loading,
    )

    model = load_equine_metric_adapter()

    assert model.training is False

    assert all(
        not p.requires_grad
        for p in model.parameters()
    )

    assert next(
        model.parameters()
    ).device.type == "cpu"

    result = model(torch.randn(1, 384))

    assert result.shape == (1, 384)
    assert torch.isfinite(result).all()


# ============================================================
# SCIENTIFIC NUMERICAL REGRESSION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FROZEN_PATH = (
    ROOT / "runs/haf2024/dino_v1/embeddings.npz"
)

ADAPTED_PATH = (
    ROOT
    / "runs/equine_v5/metric_v1"
    / "haf_adapted_embeddings.npz"
)


@pytest.mark.skipif(
    not all(
        path.is_file()
        for path in [
            DEFAULT_CHECKPOINT,
            FROZEN_PATH,
            ADAPTED_PATH,
        ]
    ),
    reason="Private research artifacts unavailable",
)
def test_haf_numerical_parity():

    model = load_equine_metric_adapter()

    with np.load(
        FROZEN_PATH,
        allow_pickle=False,
    ) as data:
        paths = data["paths"]
        frozen = torch.from_numpy(
            data["embeddings"]
        ).float()

    with np.load(
        ADAPTED_PATH,
        allow_pickle=False,
    ) as data:
        assert np.array_equal(paths, data["paths"])
        reference = data["embeddings"]

    assert frozen.shape == (88, 384)

    with torch.inference_mode():
        actual = model(frozen).numpy()

    np.testing.assert_allclose(
        actual,
        reference,
        atol=2e-6,
        rtol=0,
    )
