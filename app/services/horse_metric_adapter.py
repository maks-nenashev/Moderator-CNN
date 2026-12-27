"""
FindWay — Equine Metric Adapter M01.

Architecture: 384 -> 32 -> 384
Runtime: CPU-first, offline inference.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT = (
    BASE_DIR / "weights" / "checkpoints" / "equine_metric_v1.pt"
)

MODEL_VERSION = "equine.metric.m01.v1"

EXPECTED_SHA256 = (
    "db4670a3ad309fb49b2288cbc97b94271"
    "cb5856fdead1876ac4a0c1089a7fbbd"
)

INPUT_DIMENSION = 384
HIDDEN_DIMENSION = 32
ALPHA = 0.25
MAX_CHECKPOINT_BYTES = 1024 * 1024

EXPECTED_CONFIG = {
    "seed": 42,
    "input_dimension": INPUT_DIMENSION,
    "hidden_dimension": HIDDEN_DIMENSION,
    "alpha": ALPHA,
    "selected_epoch": 51,
}


# ============================================================
# DOMAIN ERRORS
# ============================================================

class MetricAdapterError(RuntimeError):
    """Base metric adapter error."""


class MetricAdapterIntegrityError(MetricAdapterError):
    """Checkpoint integrity verification failed."""


class MetricAdapterInputError(MetricAdapterError):
    """Invalid input embedding."""


# ============================================================
# METRIC ADAPTER ARCHITECTURE
# ============================================================

class EquineMetricAdapter(nn.Module):

    def __init__(self):
        super().__init__()

        self.down = nn.Linear(
            INPUT_DIMENSION,
            HIDDEN_DIMENSION,
            bias=False,
            dtype=torch.float32,
        )

        self.up = nn.Linear(
            HIDDEN_DIMENSION,
            INPUT_DIMENSION,
            bias=False,
            dtype=torch.float32,
        )

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if (
            x.ndim != 2
            or x.shape[0] == 0
            or x.shape[1] != INPUT_DIMENSION
        ):
            raise MetricAdapterInputError(
                "Expected non-empty embedding batch "
                "with shape (N, 384)"
            )

        x = x.to(
            device=self.down.weight.device,
            dtype=torch.float32,
        )

        if not torch.isfinite(x).all():
            raise MetricAdapterInputError(
                "Embedding contains NaN or Inf"
            )

        norms = torch.linalg.vector_norm(x, dim=1)

        if (
            not torch.isfinite(norms).all()
            or (norms <= 1e-12).any()
        ):
            raise MetricAdapterInputError(
                "Invalid embedding norm"
            )

        # Normalize the frozen DINOv2 descriptor.
        z = F.normalize(x, dim=1)

        # Residual metric adaptation.
        residual = self.up(
            F.gelu(self.down(z))
        )

        adapted = F.normalize(
            z + ALPHA * residual,
            dim=1,
        )

        # Validate output integrity.
        if not torch.isfinite(adapted).all():
            raise MetricAdapterError(
                "Adapter produced invalid values"
            )

        output_norms = torch.linalg.vector_norm(
            adapted,
            dim=1,
        )

        if not torch.allclose(
            output_norms,
            torch.ones_like(output_norms),
            atol=2e-6,
            rtol=0,
        ):
            raise MetricAdapterError(
                "Adapter output normalization failed"
            )

        return adapted

    @torch.inference_mode()
    def adapt_embedding(
        self,
        embedding: np.ndarray,
    ) -> np.ndarray:

        vector = np.asarray(embedding)

        if vector.shape != (INPUT_DIMENSION,):
            raise MetricAdapterInputError(
                "Expected embedding with shape (384,)"
            )

        tensor = torch.as_tensor(
            vector,
            dtype=torch.float32,
        ).unsqueeze(0)

        adapted = self.forward(tensor)

        return adapted.cpu().numpy()[0]


# ============================================================
# OFFLINE CHECKPOINT LOADER
# ============================================================

def load_equine_metric_adapter(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
) -> EquineMetricAdapter:

    path = Path(checkpoint_path)

    # Read a bounded number of bytes.
    with path.open("rb") as file:
        payload = file.read(
            MAX_CHECKPOINT_BYTES + 1
        )

    if len(payload) > MAX_CHECKPOINT_BYTES:
        raise MetricAdapterIntegrityError(
            "Checkpoint exceeds size limit"
        )

    # Verify artifact identity before deserialization.
    actual_hash = hashlib.sha256(
        payload
    ).hexdigest()

    if actual_hash != EXPECTED_SHA256:
        raise MetricAdapterIntegrityError(
            "Equine checkpoint SHA-256 mismatch"
        )

    checkpoint = torch.load(
        io.BytesIO(payload),
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise MetricAdapterIntegrityError(
            "Invalid checkpoint structure"
        )

    # Verify research configuration.
    config = checkpoint.get("config")

    if not isinstance(config, dict):
        raise MetricAdapterIntegrityError(
            "Missing checkpoint configuration"
        )

    for key, expected_value in EXPECTED_CONFIG.items():
        if config.get(key) != expected_value:
            raise MetricAdapterIntegrityError(
                f"Invalid configuration: {key}"
            )

    state_dict = checkpoint.get("state_dict")

    if not isinstance(state_dict, dict):
        raise MetricAdapterIntegrityError(
            "Missing state_dict"
        )

    expected_shapes = {
        "down.weight": (32, 384),
        "up.weight": (384, 32),
    }

    if set(state_dict) != set(expected_shapes):
        raise MetricAdapterIntegrityError(
            "Unexpected state_dict keys"
        )

    # Validate tensor integrity.
    for name, shape in expected_shapes.items():

        tensor = state_dict[name]

        if not isinstance(tensor, torch.Tensor):
            raise MetricAdapterIntegrityError(
                f"Invalid tensor: {name}"
            )

        if tuple(tensor.shape) != shape:
            raise MetricAdapterIntegrityError(
                f"Invalid tensor shape: {name}"
            )

        if tensor.dtype != torch.float32:
            raise MetricAdapterIntegrityError(
                f"Invalid tensor dtype: {name}"
            )

        if not torch.isfinite(tensor).all():
            raise MetricAdapterIntegrityError(
                f"Invalid tensor values: {name}"
            )

    # Initialize CPU-only inference model.
    model = EquineMetricAdapter()

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.cpu()
    model.eval()
    model.requires_grad_(False)

    return model
