"""FindWay VIRS — Independent Runtime Lifecycle.

Responsibilities:
    - Controlled pipeline initialization
    - Explicit runtime state transitions
    - Non-blocking readiness diagnostics
    - Initialization failure containment
    - Independent model lifecycle

Readiness probes never initialize models.
"""

from __future__ import annotations

import logging
import threading
import time

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from app.items.pipeline import VIRSPipeline


logger = logging.getLogger(__name__)


# ============================================================
# RUNTIME STATE CONTRACT
# ============================================================

class RuntimeState(str, Enum):

    __str__ = str.__str__
    __format__ = str.__format__
    NOT_INITIALIZED = "not_initialized"
    INITIALIZING = "initializing"
    READY = "ready"
    FAILED = "failed"


class RuntimeUnavailableError(RuntimeError):
    """VIRS runtime is unavailable."""


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    """Immutable runtime diagnostic snapshot."""

    state: RuntimeState

    initialization_ms: float | None = None

    error_code: str | None = None

    @property
    def ready(self) -> bool:
        return self.state == RuntimeState.READY

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "ready": self.ready,
            "initialization_ms": self.initialization_ms,
            "error_code": self.error_code,
        }


PipelineFactory = Callable[[], VIRSPipeline]


# ============================================================
# INDEPENDENT RUNTIME MANAGER
# ============================================================

class VIRSRuntime:
    """Manage one initialized VIRS pipeline per runtime."""

    def __init__(
        self,
        factory: PipelineFactory,
    ) -> None:

        if not callable(factory):
            raise TypeError("Pipeline factory must be callable")

        self._factory = factory

        # This lock protects short state transitions only.
        # Never hold it during expensive model loading.
        self._state_lock = threading.Lock()

        self._pipeline: VIRSPipeline | None = None

        self._snapshot = RuntimeSnapshot(
            state=RuntimeState.NOT_INITIALIZED,
        )

    # --------------------------------------------------------
    # READINESS DIAGNOSTICS
    # --------------------------------------------------------

    def snapshot(self) -> RuntimeSnapshot:
        """Return state without triggering model loading."""

        with self._state_lock:
            return self._snapshot

    # --------------------------------------------------------
    # CONTROLLED INITIALIZATION
    # --------------------------------------------------------

    def initialize(self) -> VIRSPipeline:
        """Initialize once without queueing competing callers."""

        with self._state_lock:

            state = self._snapshot.state

            if state == RuntimeState.READY:

                if self._pipeline is None:
                    raise RuntimeUnavailableError(
                        "Runtime invariant violated"
                    )

                return self._pipeline

            if state == RuntimeState.INITIALIZING:
                raise RuntimeUnavailableError(
                    "virs_initializing"
                )

            if state == RuntimeState.FAILED:
                raise RuntimeUnavailableError(
                    "virs_initialization_failed"
                )

            self._snapshot = RuntimeSnapshot(
                state=RuntimeState.INITIALIZING,
            )

        logger.info(
            "INITIALIZING | Loading inference models"
        )

        started = time.perf_counter()

        # Expensive initialization occurs outside the state lock.
        try:
            pipeline = self._factory()

            if not isinstance(pipeline, VIRSPipeline):
                raise TypeError(
                    "Factory returned an invalid pipeline"
                )

        except Exception as exc:

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            with self._state_lock:

                self._pipeline = None

                self._snapshot = RuntimeSnapshot(
                    state=RuntimeState.FAILED,
                    initialization_ms=elapsed,
                    error_code="virs_initialization_failed",
                )

            logger.exception(
                "VIRS runtime initialization failed"
            )

            raise RuntimeUnavailableError(
                "virs_initialization_failed"
            ) from exc

        elapsed = (
            time.perf_counter() - started
        ) * 1000

        # Publish the pipeline only after successful initialization.
        with self._state_lock:

            self._pipeline = pipeline

            self._snapshot = RuntimeSnapshot(
                state=RuntimeState.READY,
                initialization_ms=elapsed,
            )

        logger.info(
            "READY | Runtime initialized in %.2f ms",
            elapsed,
        )

        return pipeline

    # --------------------------------------------------------
    # READY PIPELINE ACCESS
    # --------------------------------------------------------

    def get_pipeline(self) -> VIRSPipeline:
        """Return the initialized pipeline without side effects."""

        with self._state_lock:

            if (
                self._snapshot.state != RuntimeState.READY
                or self._pipeline is None
            ):
                raise RuntimeUnavailableError(
                    f"virs_{self._snapshot.state.value}"
                )

            return self._pipeline
