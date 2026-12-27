"""FindWay VIRS — Pipeline factory initialization tests.

Validate controlled model preloading without loading
real neural network checkpoints.
"""

from unittest.mock import Mock, call

import pytest

import app.items.pipeline as pipeline_module

from app.items.config import DEFAULT_CONFIG
from app.items.pipeline import (
    VIRSPipeline,
    create_virs_pipeline,
)
from app.items.runtime import (
    RuntimeState,
    RuntimeUnavailableError,
    VIRSRuntime,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def registry(monkeypatch):
    """Replace the real registry with an isolated mock."""

    instance = Mock()

    constructor = Mock(return_value=instance)

    monkeypatch.setattr(
        pipeline_module,
        "VIRSModelRegistry",
        constructor,
    )

    return instance


# ============================================================
# LAZY INITIALIZATION
# ============================================================

def test_factory_is_lazy_by_default(registry):

    pipeline = create_virs_pipeline()

    assert isinstance(pipeline, VIRSPipeline)

    registry.get_model.assert_not_called()


def test_explicit_lazy_initialization(registry):

    create_virs_pipeline(
        preload_models=False,
    )

    registry.get_model.assert_not_called()


# ============================================================
# CONTROLLED PRELOADING
# ============================================================

def test_factory_preloads_required_models(registry):

    pipeline = create_virs_pipeline(
        preload_models=True,
    )

    assert isinstance(pipeline, VIRSPipeline)

    assert registry.get_model.call_args_list == [
        call(model_id)
        for model_id, _ in expected_model_loaders()
    ]


def test_factory_registers_required_loaders(registry):

    create_virs_pipeline(
        preload_models=True,
    )

    assert registry.register_loader.call_args_list == [
        call(model_id, loader)
        for model_id, loader in expected_model_loaders()
    ]


# ============================================================
# FAILURE CONTAINMENT
# ============================================================

def test_detector_initialization_failure(registry):

    registry.get_model.side_effect = RuntimeError(
        "Detector initialization failed"
    )

    with pytest.raises(RuntimeError):

        create_virs_pipeline(
            preload_models=True,
        )

    registry.get_model.assert_called_once_with(
        DEFAULT_CONFIG.detection.model_id
    )


def test_embedding_initialization_failure(registry):

    registry.get_model.side_effect = [
        object(),
        RuntimeError("Embedding initialization failed"),
    ]

    with pytest.raises(RuntimeError):

        create_virs_pipeline(
            preload_models=True,
        )

    assert registry.get_model.call_count == 2


# ============================================================
# RUNTIME INTEGRATION
# ============================================================

def test_runtime_ready_after_preloading(registry):

    runtime = VIRSRuntime(
        lambda: create_virs_pipeline(
            preload_models=True
        )
    )

    pipeline = runtime.initialize()

    assert isinstance(pipeline, VIRSPipeline)
    assert runtime.snapshot().state == RuntimeState.READY
    assert runtime.get_pipeline() is pipeline

    assert registry.get_model.call_count == len(expected_model_loaders())


def test_runtime_failed_after_preloading_error(registry):

    registry.get_model.side_effect = [
        object(),
        RuntimeError("Checkpoint validation failed"),
    ]

    runtime = VIRSRuntime(
        lambda: create_virs_pipeline(
            preload_models=True
        )
    )

    with pytest.raises(RuntimeUnavailableError):
        runtime.initialize()

    assert runtime.snapshot().state == RuntimeState.FAILED

    with pytest.raises(RuntimeUnavailableError):
        runtime.get_pipeline()


def expected_model_loaders():
    """Expected model registry contract for each ReID profile."""
    from app.items.config import ACTIVE_BICYCLE_REID
    from app.items.extractors.embedding import load_bicycle_projection

    loaders = [
        (
            DEFAULT_CONFIG.detection.model_id,
            pipeline_module.load_yolo_model,
        ),
        (
            DEFAULT_CONFIG.embedding.model_id,
            pipeline_module.load_dinov2_model,
        ),
    ]

    if ACTIVE_BICYCLE_REID == "projection_v1":
        loaders.append((
            "findway_bicycle_reid_v1",
            load_bicycle_projection,
        ))

    return loaders


def test_motorcycle_shares_registry_and_backbone(registry):
    from app.items.config import VIRSConfig, MotorcycleConfig, EmbeddingConfig
    from app.items.extractors.embedding import load_metric_projection
    from app.items.schemas import ItemCategory

    config = VIRSConfig(
        embedding=EmbeddingConfig(projection_model_id="findway_motorcycle_reid_v1"),
        motorcycle=MotorcycleConfig(),
    )
    pipeline = create_virs_pipeline(preload_models=True, motorcycle_config=config)
    assert set(pipeline._strategies) == {ItemCategory.BICYCLE, ItemCategory.MOTORCYCLE}
    motorcycle = pipeline._strategies[ItemCategory.MOTORCYCLE]
    bicycle = pipeline._strategies[ItemCategory.BICYCLE]
    assert motorcycle._embedder._registry is bicycle._embedder._registry
    assert motorcycle._embedder._registry is registry
    assert registry.get_model.call_args_list.count(call(config.embedding.model_id)) == 1
    assert registry.get_model.call_args_list.count(call("findway_motorcycle_reid_v1")) == 1
    assert call("findway_motorcycle_reid_v1", load_metric_projection) in registry.register_loader.call_args_list
    motorcycle._detector.detect = Mock(return_value=[])
    from PIL import Image
    result = motorcycle.analyze(Image.new("RGB", (40, 40)))
    assert result.warnings == ("motorcycle_not_detected",)
    assert motorcycle._detector.detect.call_args.kwargs["class_id"] == 3
    assert motorcycle._detector.detect.call_args.kwargs["class_name"] == "motorcycle" 
