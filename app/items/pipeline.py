"""
FindWay VIRS — Category-Aware Pipeline Orchestrator.

Responsibilities:
    - Input validation
    - Image decoding and EXIF normalization
    - Resource admission control
    - Category routing
    - Structured response construction
    - End-to-end telemetry

The pipeline does not perform identity decisions.
"""

from __future__ import annotations

import hashlib
import io
import threading
import time

from PIL import Image, ImageOps, UnidentifiedImageError

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)

from app.items.registry import VIRSModelRegistry

from app.items.verification.pair import PairVerificationService
from app.items.schemas import VerifyPairResponse

from app.items.categories.base import CategoryStrategy
from app.items.categories.bicycle import BicycleStrategy
from app.items.categories.vehicle import VehicleStrategy
from app.items.categories.full_frame import FullFrameStrategy

from app.items.extractors.detector import (
    YOLODetector,
    load_yolo_model,
)

from app.items.extractors.embedding import (
    DINOv2Embedder,
    load_dinov2_model,
)

from app.items.schemas import (
    AnalyzeResponse,
    ImageMetadata,
    ItemCategory,
    ProcessingStatus,
    TimingBreakdown,
)


# ============================================================
# PIPELINE EXCEPTIONS
# ============================================================

class PipelineError(RuntimeError):
    """Base VIRS pipeline exception."""


class ImageValidationError(PipelineError):
    """Invalid or unsupported input image."""


class PipelineBusyError(PipelineError):
    """Inference capacity is currently exhausted."""


# ============================================================
# VIRS PIPELINE
# ============================================================

class VIRSPipeline:
    """
    Category-aware visual retrieval orchestrator.

    One pipeline instance should be shared per process.
    """

    SUPPORTED_IMAGE_FORMATS = frozenset({
        "JPEG",
        "PNG",
        "WEBP",
    })

    def __init__(
        self,
        config: VIRSConfig = DEFAULT_CONFIG,
        strategies: tuple[CategoryStrategy, ...] = (),
    ) -> None:

        self._config = config

        self._pair_service = PairVerificationService(config)

        capacity = config.runtime.max_concurrent_inference

        if capacity < 1:
            raise ValueError("Invalid inference capacity")

        # Reject excess work instead of creating
        # an unbounded internal inference queue.
        self._capacity = threading.BoundedSemaphore(
            capacity
        )

        self._strategies: dict[
            ItemCategory,
            CategoryStrategy,
        ] = {}

        for strategy in strategies:
            self.register_strategy(strategy)

    # --------------------------------------------------------
    # CATEGORY REGISTRATION
    # --------------------------------------------------------

    def register_strategy(
        self,
        strategy: CategoryStrategy,
    ) -> None:
        """Register a strategy during pipeline initialization."""

        category = strategy.category

        if category in self._strategies:
            raise PipelineError(
                f"Category already registered: {category.value}"
            )

        self._strategies[category] = strategy

    # --------------------------------------------------------
    # IMAGE DECODING AND VALIDATION
    # --------------------------------------------------------

    def decode_image(
        self,
        payload: bytes,
    ) -> tuple[Image.Image, ImageMetadata]:
        """Validate and decode an image with explicit limits."""

        settings = self._config.runtime

        if not isinstance(payload, bytes):
            raise ImageValidationError("Expected image bytes")

        if not payload:
            raise ImageValidationError("Empty image payload")

        if len(payload) > settings.max_image_bytes:
            raise ImageValidationError(
                "Image byte limit exceeded"
            )

        try:
            with Image.open(io.BytesIO(payload)) as source:

                if source.format not in self.SUPPORTED_IMAGE_FORMATS:
                    raise ImageValidationError(
                        "Unsupported image format"
                    )

                width, height = source.size

                if width <= 0 or height <= 0:
                    raise ImageValidationError(
                        "Invalid image dimensions"
                    )

                if width * height > settings.max_image_pixels:
                    raise ImageValidationError(
                        "Image pixel limit exceeded"
                    )

                if getattr(source, "is_animated", False):
                    raise ImageValidationError(
                        "Animated images are not supported"
                    )

                # Decode only after validating dimensions.
                source.load()

                image = ImageOps.exif_transpose(
                    source
                ).convert("RGB")

        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            ValueError,
            SyntaxError,
        ) as exc:
            raise ImageValidationError(
                "Cannot decode input image"
            ) from exc

        # Limit the maximum processed image dimension.
        image.thumbnail(
            (
                settings.max_image_dimension,
                settings.max_image_dimension,
            ),
            resample=Image.Resampling.LANCZOS,
        )

        metadata = ImageMetadata(
            width=image.width,
            height=image.height,
            sha256=hashlib.sha256(payload).hexdigest(),
        )

        return image, metadata

    # --------------------------------------------------------
    # MAIN ANALYSIS ENTRY POINT
    # --------------------------------------------------------

    def analyze(
        self,
        payload: bytes,
        category: ItemCategory,
    ) -> AnalyzeResponse:
        """Execute a category-aware image analysis request."""

        started = time.perf_counter()

        strategy = self._strategies.get(category)

        if strategy is None:
            return AnalyzeResponse(
                category=category,
                status=ProcessingStatus.UNSUPPORTED,
                warnings=["category_not_implemented"],
                timing=TimingBreakdown(
                    total_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        # Admission control before decoding or inference.
        acquired = self._capacity.acquire(
            blocking=False
        )

        if not acquired:
            raise PipelineBusyError(
                "VIRS inference capacity exhausted"
            )

        try:
            decode_started = time.perf_counter()

            image, metadata = self.decode_image(
                payload
            )

            decode_ms = (
                time.perf_counter() - decode_started
            ) * 1000

            result = strategy.analyze(image)

            return AnalyzeResponse(
                category=category,
                status=result.status,
                image=metadata,
                detection=result.detection,
                features=list(result.features),
                warnings=list(result.warnings),
                timing=TimingBreakdown(
                    decode_ms=decode_ms,
                    detection_ms=result.detection_ms,
                    preprocessing_ms=result.preprocessing_ms,
                    embedding_ms=result.embedding_ms,
                    total_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        finally:
            # Release capacity even when processing fails.
            self._capacity.release()



    # --------------------------------------------------------
    # PAIR VERIFICATION ENTRY POINT
    # --------------------------------------------------------

    def verify_pair(
        self,
        payload_a: bytes,
        payload_b: bytes,
        category: ItemCategory,
    ) -> VerifyPairResponse:
        """
        Compare two images under one resource admission slot.

        Each image is decoded and detected exactly once.
        Global and local evidence reuse the same retained ROI.
        """

        started = time.perf_counter()

        strategy = self._strategies.get(category)

        if strategy is None:
            return VerifyPairResponse(
                category=category,
                status=ProcessingStatus.UNSUPPORTED,
                warnings=["category_not_implemented"],
                timing=TimingBreakdown(
                    total_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        acquired = self._capacity.acquire(
            blocking=False
        )

        if not acquired:
            raise PipelineBusyError(
                "VIRS inference capacity exhausted"
            )

        try:
            # Decode both images before expensive inference.
            decode_started = time.perf_counter()

            image_a, _ = self.decode_image(payload_a)
            image_b, _ = self.decode_image(payload_b)

            decode_ms = (
                time.perf_counter() - decode_started
            ) * 1000

            # Reuse the same category strategy and ML engines.
            result_a = strategy.analyze(image_a)
            result_b = strategy.analyze(image_b)

            # Compare independent visual evidence.
            evidence = self._pair_service.verify(
                result_a,
                result_b,
            )

            return VerifyPairResponse(
                category=category,
                status=evidence.status,
                cosine_similarity=evidence.cosine_similarity,
                feature_namespace=evidence.feature_namespace,
                geometric_evidence=evidence.geometric_evidence,
                warnings=list(evidence.warnings),
                timing=TimingBreakdown(
                    decode_ms=decode_ms,
                    detection_ms=(
                        result_a.detection_ms
                        + result_b.detection_ms
                    ),
                    preprocessing_ms=(
                        result_a.preprocessing_ms
                        + result_b.preprocessing_ms
                    ),
                    embedding_ms=(
                        result_a.embedding_ms
                        + result_b.embedding_ms
                    ),
                    verification_ms=evidence.verification_ms,
                    total_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        finally:
            self._capacity.release()


# ============================================================
# DEFAULT PIPELINE FACTORY
# ============================================================

def create_virs_pipeline(
    config: VIRSConfig = DEFAULT_CONFIG,
    *,
    preload_models: bool = False,
    motorcycle_config: VIRSConfig | None = None,
    bag_config: VIRSConfig | None = None,
    jewelry_config: VIRSConfig | None = None,
    other_config: VIRSConfig | None = None,
) -> VIRSPipeline:
    """
    Build the independent VIRS object graph.

    Model initialization remains lazy by default.

    When preload_models is enabled, all mandatory
    model artifacts are validated and loaded before
    the pipeline is returned.

    No existing biometrics services are imported.
    """

    registry = VIRSModelRegistry(config=config)

    registry.register_loader(
        config.detection.model_id,
        load_yolo_model,
    )

    registry.register_loader(
        config.embedding.model_id,
        load_dinov2_model,
    )

    detector = YOLODetector(
        registry=registry,
        config=config,
    )

    embedder = DINOv2Embedder(
        registry=registry,
        config=config,
    )

    bicycle = BicycleStrategy(
        detector=detector,
        embedder=embedder,
        config=config,
    )

    strategies: list[CategoryStrategy] = [bicycle]
    extra_models: list[str] = []

    if motorcycle_config is not None:
        settings = motorcycle_config.motorcycle
        if settings is None:
            raise ValueError("Missing motorcycle settings")
        if motorcycle_config.embedding.model_id != config.embedding.model_id:
            raise ValueError("Vehicle strategies must share the configured backbone")

        motorcycle_detector = detector
        motorcycle_detector_id = motorcycle_config.detection.model_id
        if motorcycle_detector_id != config.detection.model_id:
            registry.register_loader(motorcycle_detector_id, load_yolo_model)
            motorcycle_detector = YOLODetector(registry, motorcycle_config)
            extra_models.append(motorcycle_detector_id)
        elif motorcycle_config.detection != config.detection:
            motorcycle_detector = YOLODetector(registry, motorcycle_config)

        motorcycle_embedder = DINOv2Embedder(registry, motorcycle_config)
        projection_id = motorcycle_config.embedding.projection_model_id
        if projection_id is not None:
            extra_models.append(projection_id)

        strategies.append(VehicleStrategy(
            motorcycle_detector, motorcycle_embedder, settings,
        ))

    for full_frame_category, full_frame_config in (
        (ItemCategory.BAG, bag_config),
        (ItemCategory.JEWELRY, jewelry_config),
        (ItemCategory.OTHER, other_config),
    ):
        if full_frame_config is None:
            continue

        settings = getattr(full_frame_config, full_frame_category.value)

        if settings is None:
            raise ValueError(f"Missing {full_frame_category.value} settings")

        if full_frame_config.embedding.model_id != config.embedding.model_id:
            if full_frame_category != ItemCategory.OTHER:
                raise ValueError(
                    f"{full_frame_category.value.capitalize()} strategy requires shared backbone"
                )
            extra_backbone_id = full_frame_config.embedding.model_id
            registry.register_loader(
                extra_backbone_id,
                load_dinov2_model,
            )
            if extra_backbone_id not in extra_models:
                extra_models.append(extra_backbone_id)

        full_frame_embedder = DINOv2Embedder(registry, full_frame_config)

        if full_frame_config.embedding.projection_model_id is not None:
            extra_models.append(
                full_frame_config.embedding.projection_model_id
            )

        strategies.append(
            FullFrameStrategy(
                full_frame_embedder,
                full_frame_category,
                settings.feature_namespace,
            )
        )

    # Construct the complete pipeline before loading
    # mandatory model artifacts.
    pipeline = VIRSPipeline(
        config=config,
        strategies=tuple(strategies),
    )

    # Controlled initialization for runtime readiness.
    # The same registry is retained by both extractors.
    if preload_models:
        registry.get_model(config.detection.model_id)
        registry.get_model(config.embedding.model_id)

        if config.embedding.projection_model_id is not None:
            registry.get_model(
                config.embedding.projection_model_id
            )

        for model_id in extra_models:
            registry.get_model(model_id)

    return pipeline
