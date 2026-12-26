"""
FindWay VIRS — Global Visual Embedding Engine.

Responsibilities:
    - Independent local DINOv2 initialization
    - Aspect-ratio-preserving preprocessing
    - Global visual feature extraction
    - L2 embedding normalization
    - Versioned feature representation

The engine does not perform object detection,
candidate retrieval or identity decisions.
"""

from __future__ import annotations

import threading

from typing import Any

import numpy as np
import torch

from PIL import Image, ImageOps

from app.items.config import (
    DEFAULT_CONFIG,
    VIRSConfig,
)

from app.items.registry import (
    ModelArtifact,
    VIRSModelRegistry,
)

from app.items.schemas import (
    FeatureType,
    VisualFeature,
)


# ============================================================
# EMBEDDING EXCEPTIONS
# ============================================================

class EmbeddingError(RuntimeError):
    """Visual feature extraction failure."""


# ============================================================
# INDEPENDENT LOCAL MODEL LOADER
# ============================================================

SUPPORTED_DINOV2_ARCHITECTURES: dict[str, int] = {
    "dinov2_vits14": 384,
    "dinov2_vitb14_reg": 768,
}


def load_dinov2_model(artifact: ModelArtifact) -> Any:
    """
    Initialize DINOv2 exclusively from local artifacts.

    The existing animal biometrics registry is not used.
    """

    if artifact.framework != "pytorch":
        raise EmbeddingError("Unexpected model framework")

    expected_dimensions = SUPPORTED_DINOV2_ARCHITECTURES.get(
        artifact.architecture
    )
    if expected_dimensions is None:
        raise EmbeddingError("Unexpected model architecture")

    if artifact.task != "global_visual_embedding":
        raise EmbeddingError("Unexpected model task")

    if artifact.dimensions != expected_dimensions:
        raise EmbeddingError("Unexpected embedding dimensions")

    if not artifact.path.is_file():
        raise EmbeddingError("Local checkpoint missing")

    if artifact.source_path is None:
        raise EmbeddingError("Local DINOv2 source missing")

    if not (artifact.source_path / "hubconf.py").is_file():
        raise EmbeddingError("Invalid local DINOv2 source")

    # Load architecture without pretrained network requests.
    model = torch.hub.load(
        str(artifact.source_path),
        artifact.architecture,
        source="local",
        pretrained=False,
    )

    # Restrict checkpoint deserialization to weights.
    state_dict = torch.load(
        artifact.path,
        map_location="cpu",
        weights_only=True,
    )

    # Reject incompatible or incomplete checkpoints.
    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model = model.to("cpu").eval()
    model.requires_grad_(False)

    return model


# ============================================================
# GLOBAL EMBEDDING ENGINE
# ============================================================

def load_metric_projection(
    artifact: ModelArtifact,
) -> torch.Tensor:

    checkpoint = torch.load(
        artifact.path,
        map_location="cpu",
        weights_only=True,
    )

    expected = {
        "model_id": artifact.model_id,
        "architecture": "linear_projection",
        "input_dimensions": 384,
        "output_dimensions": 128,
        "detector": (
            None
            if artifact.model_id in ("findway_bag_reid_v1", "findway_jewelry_reid_v1")
            else "items_yolov8n"
        ),
        "backbone": "items_dinov2_vits14",
    }

    if artifact.model_id in ("findway_bag_reid_v1", "findway_jewelry_reid_v1"):
        expected["extraction"] = "fullframe"

    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise EmbeddingError(
                f"Invalid projection metadata: {key}"
            )

    weight = checkpoint["state_dict"]["projection.weight"]

    if tuple(weight.shape) != (128, 384):
        raise EmbeddingError("Invalid projection dimensions")

    if not torch.isfinite(weight).all():
        raise EmbeddingError("Invalid projection weights")

    return weight.detach().float().cpu()


# Compatibility for existing imports; both categories use one loader.
load_bicycle_projection = load_metric_projection


class DINOv2Embedder:
    """Shared CPU-first global visual feature extractor."""

    def __init__(
        self,
        registry: VIRSModelRegistry,
        config: VIRSConfig = DEFAULT_CONFIG,
    ) -> None:

        self._registry = registry
        self._config = config
        self._inference_lock = threading.Lock()

        projection_id = config.embedding.projection_model_id

        if projection_id is not None:
            registry.register_loader(
                projection_id,
                load_metric_projection,
            )

        if config.runtime.device != "cpu":
            raise EmbeddingError(
                "VIRS embedding engine currently requires CPU"
            )

    # --------------------------------------------------------
    # MODEL IDENTIFIER
    # --------------------------------------------------------

    @property
    def model_id(self) -> str:
        """Return configured embedding model identifier."""

        return self._config.embedding.model_id

    # --------------------------------------------------------
    # IMAGE PREPROCESSING
    # --------------------------------------------------------

    def preprocess(
        self,
        image: Image.Image,
    ) -> torch.Tensor:
        """
        Preserve object proportions using square padding.

        Processing sequence:
            1. RGB conversion
            2. Aspect-ratio-preserving resize
            3. Centered neutral padding
            4. ImageNet normalization
            5. BCHW tensor conversion
        """

        if not isinstance(image, Image.Image):
            raise EmbeddingError("Expected a PIL image")

        width, height = image.size

        if width <= 0 or height <= 0:
            raise EmbeddingError("Invalid image dimensions")

        if width * height > self._config.runtime.max_image_pixels:
            raise EmbeddingError("Image pixel limit exceeded")

        settings = self._config.embedding
        size = settings.image_size

        rgb = image.convert("RGB")

        resized = ImageOps.contain(
            rgb,
            (size, size),
            method=Image.Resampling.BICUBIC,
        )

        # Padding approximately equal to ImageNet RGB mean.
        padding_color = tuple(
            round(value * 255)
            for value in settings.imagenet_mean
        )

        canvas = Image.new(
            "RGB",
            (size, size),
            color=padding_color,
        )

        offset = (
            (size - resized.width) // 2,
            (size - resized.height) // 2,
        )

        canvas.paste(resized, offset)

        array = np.asarray(
            canvas,
            dtype=np.float32,
        ) / 255.0

        tensor = torch.from_numpy(
            array.copy()
        ).permute(2, 0, 1).contiguous()

        mean = torch.tensor(
            settings.imagenet_mean,
            dtype=torch.float32,
        ).view(3, 1, 1)

        std = torch.tensor(
            settings.imagenet_std,
            dtype=torch.float32,
        ).view(3, 1, 1)

        tensor = (tensor - mean) / std

        return tensor.unsqueeze(0)

    # --------------------------------------------------------
    # GLOBAL FEATURE EXTRACTION
    # --------------------------------------------------------

    def extract(
        self,
        image: Image.Image,
        namespace: str,
    ) -> VisualFeature:
        """Extract a versioned global visual embedding."""

        if not namespace or not namespace.strip():
            raise EmbeddingError(
                "Feature namespace is required"
            )

        tensor = self.preprocess(image)

        settings = self._config.embedding

        with self._inference_lock:

            model = self._registry.get_model(
                self.model_id
            )

            artifact = self._registry.get_artifact(
                self.model_id
            )

            if artifact.dimensions != settings.dimensions:
                raise EmbeddingError(
                    "Manifest and configuration dimensions mismatch"
                )

            try:
                with torch.inference_mode():
                    output = model(tensor)

            except Exception as exc:
                raise EmbeddingError(
                    "DINOv2 inference failed"
                ) from exc

            if not isinstance(output, torch.Tensor):
                raise EmbeddingError(
                    "Unexpected model output type"
                )

            expected_shape = (
                1,
                settings.dimensions,
            )

            if tuple(output.shape) != expected_shape:
                raise EmbeddingError(
                    f"Unexpected output shape: {output.shape}"
                )

            vector = output[0].detach().float().cpu()

            if not torch.isfinite(vector).all():
                raise EmbeddingError(
                    "Embedding contains non-finite values"
                )

            if settings.normalize_embeddings:

                norm = torch.linalg.vector_norm(vector)

                if not torch.isfinite(norm) or norm.item() <= 1e-12:
                    raise EmbeddingError(
                        "Cannot normalize invalid embedding"
                    )

                vector = vector / norm

            projection_id = settings.projection_model_id

            if projection_id is not None:

                expected_backbone = (
                    "b938bf1bc15cd2ec0feacfe3a1bb553fe"
                    "8ea9ca46a7e1d8d00217f29aef60cd9"
                )

                if artifact.sha256 != expected_backbone:
                    raise EmbeddingError(
                        "Incompatible ReID backbone"
                    )

                weight = self._registry.get_model(
                    projection_id
                )

                with torch.inference_mode():

                    vector = torch.nn.functional.linear(
                        vector,
                        weight,
                    )

                    norm = torch.linalg.vector_norm(vector)

                    if (
                        not torch.isfinite(vector).all()
                        or not torch.isfinite(norm)
                        or norm.item() <= 1e-12
                    ):
                        raise EmbeddingError(
                            "Invalid ReID vector"
                        )

                    vector = vector / norm

                    # Preserve existing pgvector dimensions.
                    vector = torch.nn.functional.pad(
                        vector,
                        (0, 256),
                    )

                artifact = self._registry.get_artifact(
                    projection_id
                )

            embedding = vector.tolist()

        return VisualFeature(
            feature_type=FeatureType.GLOBAL_VISUAL,
            namespace=namespace,
            model_id=artifact.model_id,
            model_version=artifact.version,
            checkpoint_sha256=artifact.sha256,
            preprocessing_version=settings.preprocessing_version,
            dimensions=settings.dimensions,
            normalized=settings.normalize_embeddings,
            embedding=embedding,
        )
