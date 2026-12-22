"""FindWay VIRS — Bicycle strategy using shared vehicle processing."""

from app.items.config import DEFAULT_CONFIG, VIRSConfig
from app.items.categories.vehicle import VehicleStrategy
from app.items.extractors.detector import YOLODetector
from app.items.extractors.embedding import DINOv2Embedder


class BicycleStrategy(VehicleStrategy):
    """Preserve the bicycle configuration and existing strategy interface."""

    def __init__(
        self,
        detector: YOLODetector,
        embedder: DINOv2Embedder,
        config: VIRSConfig = DEFAULT_CONFIG,
    ) -> None:
        super().__init__(detector, embedder, config.bicycle)
