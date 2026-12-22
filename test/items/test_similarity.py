"""
FindWay VIRS — Cosine Similarity Unit Tests.
"""

import pytest

from app.items.schemas import (
    FeatureType,
    VisualFeature,
)

from app.items.verification.similarity import (
    CosineSimilarityEngine,
    IncompatibleFeaturesError,
    SimilarityError,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def engine():
    return CosineSimilarityEngine()


def make_feature(vector, **overrides):

    data = {
        "feature_type": FeatureType.GLOBAL_VISUAL,
        "namespace": "virs.bicycle.global.v1",
        "model_id": "items_dinov2_vits14",
        "model_version": "1.0.0",
        "checkpoint_sha256": "a" * 64,
        "preprocessing_version": "items_rgb_pad_v1",
        "dimensions": len(vector),
        "normalized": False,
        "embedding": vector,
    }

    data.update(overrides)

    return VisualFeature(**data)


# ============================================================
# NUMERICAL TESTS
# ============================================================

def test_identical_vectors(engine):

    a = make_feature([1.0, 0.0, 0.0])
    b = make_feature([1.0, 0.0, 0.0])

    assert engine.compare(a, b) == pytest.approx(1.0)


def test_orthogonal_vectors(engine):

    a = make_feature([1.0, 0.0, 0.0])
    b = make_feature([0.0, 1.0, 0.0])

    assert engine.compare(a, b) == pytest.approx(0.0)


def test_opposite_vectors(engine):

    a = make_feature([1.0, 0.0, 0.0])
    b = make_feature([-1.0, 0.0, 0.0])

    assert engine.compare(a, b) == pytest.approx(-1.0)


def test_scale_invariance(engine):

    a = make_feature([1.0, 2.0, 3.0])
    b = make_feature([10.0, 20.0, 30.0])

    assert engine.compare(a, b) == pytest.approx(1.0)


def test_symmetry(engine):

    a = make_feature([1.0, 2.0, 3.0])
    b = make_feature([3.0, 1.0, 2.0])

    assert engine.compare(a, b) == pytest.approx(
        engine.compare(b, a)
    )


def test_zero_vector_rejected(engine):

    a = make_feature([0.0, 0.0, 0.0])
    b = make_feature([1.0, 0.0, 0.0])

    with pytest.raises(SimilarityError):
        engine.compare(a, b)


# ============================================================
# FEATURE COMPATIBILITY TESTS
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("namespace", "virs.car.global.v1"),
        ("model_id", "another_model"),
        ("model_version", "2.0.0"),
        ("checkpoint_sha256", "b" * 64),
        ("preprocessing_version", "items_rgb_pad_v2"),
        ("feature_type", FeatureType.LOCAL_VISUAL),
    ],
)
def test_incompatible_features(
    engine,
    field,
    value,
):

    a = make_feature([1.0, 0.0, 0.0])

    b = make_feature(
        [1.0, 0.0, 0.0],
        **{field: value},
    )

    with pytest.raises(IncompatibleFeaturesError):
        engine.compare(a, b)


def test_dimension_mismatch(engine):

    a = make_feature([1.0, 0.0, 0.0])
    b = make_feature([1.0, 0.0])

    with pytest.raises(IncompatibleFeaturesError):
        engine.compare(a, b)
