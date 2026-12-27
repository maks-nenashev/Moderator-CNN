"""Reusable full-frame visual retrieval strategy."""

import time

from PIL import Image

from app.items.categories.base import (
    CategoryStrategy,
    CategoryResult,
)
from app.items.extractors.embedding import DINOv2Embedder
from app.items.schemas import ItemCategory, ProcessingStatus


class FullFrameStrategy(CategoryStrategy):

    def __init__(
        self,
        embedder: DINOv2Embedder,
        category: ItemCategory,
        namespace: str,
    ):
        self._embedder = embedder
        self._category = category
        self._namespace = namespace

    @property
    def category(self) -> ItemCategory:
        return self._category

    def analyze(self, image: Image.Image) -> CategoryResult:
        started = time.perf_counter()

        feature = self._embedder.extract(
            image=image,
            namespace=self._namespace,
        )

        return CategoryResult(
            status=ProcessingStatus.PROCESSED,
            features=(feature,),
            roi=image,
            embedding_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
