"""
FindWay VIRS — Category Strategy Contract.

Defines category-specific processing interfaces
and internal evidence representation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from app.items.schemas import (
    DetectionResult,
    ItemCategory,
    ProcessingStatus,
    VisualFeature,
)


# ============================================================
# INTERNAL CATEGORY PROCESSING RESULT
# ============================================================

@dataclass(frozen=True, slots=True)
class CategoryResult:
    """
    Internal category processing result.

    ROI is retained for downstream geometric verification.
    It is not serialized into the public API response.
    """

    status: ProcessingStatus

    detection: DetectionResult | None = None

    features: tuple[VisualFeature, ...] = ()

    warnings: tuple[str, ...] = ()

    detection_ms: float = 0.0
    preprocessing_ms: float = 0.0
    embedding_ms: float = 0.0

    roi: Image.Image | None = None


# ============================================================
# ABSTRACT CATEGORY STRATEGY
# ============================================================

class CategoryStrategy(ABC):
    """Category-specific visual evidence extraction contract."""

    @property
    @abstractmethod
    def category(self) -> ItemCategory:
        """Return the supported category."""

    @abstractmethod
    def analyze(
        self,
        image: Image.Image,
    ) -> CategoryResult:
        """Extract category-specific visual evidence."""
