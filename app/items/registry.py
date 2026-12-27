"""
FindWay VIRS — Independent Model Registry.

Responsibilities:
    - Local model artifact resolution
    - SHA-256 integrity verification
    - Lazy model initialization
    - Thread-safe model caching
    - Independent model lifecycle
    - Fail-closed artifact validation

No existing animal biometrics registry is imported.
No neural networks are initialized during module import.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.items.config import (
    DEFAULT_CONFIG,
    MANIFEST_PATH,
    VIRSConfig,
)


# ============================================================
# REGISTRY EXCEPTIONS
# ============================================================

class RegistryError(RuntimeError):
    """Base exception for VIRS registry failures."""


class ManifestError(RegistryError):
    """Invalid or unavailable model manifest."""


class ModelNotRegisteredError(RegistryError):
    """Requested model is not registered."""


class ModelNotReadyError(RegistryError):
    """Model artifacts are not ready for inference."""


class ModelIntegrityError(RegistryError):
    """Model artifact integrity verification failed."""


class ModelLoadError(RegistryError):
    """Model initialization failed."""


# ============================================================
# MODEL ARTIFACT CONTRACT
# ============================================================

@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Validated metadata for a local model artifact."""

    model_id: str
    version: str
    framework: str
    architecture: str
    task: str

    path: Path
    sha256: str

    source_path: Path | None = None
    source_revision: str | None = None
    dimensions: int | None = None


ModelLoader = Callable[[ModelArtifact], Any]


# ============================================================
# INDEPENDENT VIRS REGISTRY
# ============================================================

class VIRSModelRegistry:
    """
    Thread-safe registry for independent VIRS models.

    Each model is initialized once per registry instance.

    Registry synchronization protects initialization.
    Inference synchronization belongs to the runtime layer.
    """

    def __init__(
        self,
        config: VIRSConfig = DEFAULT_CONFIG,
        manifest_path: Path = MANIFEST_PATH,
    ) -> None:

        self._config = config
        self._manifest_path = manifest_path.resolve()
        self._models_dir = self._manifest_path.parent

        self._lock = threading.RLock()

        self._models: dict[str, Any] = {}

        self._artifacts: dict[str, ModelArtifact] = {}

        self._loaders: dict[str, ModelLoader] = {}

        self._manifest = self._read_manifest()

    # --------------------------------------------------------
    # MANIFEST VALIDATION
    # --------------------------------------------------------

    def _read_manifest(self) -> dict[str, Any]:
        """Read and validate the manifest structure."""

        try:
            with self._manifest_path.open(
                encoding="utf-8"
            ) as file:
                manifest = json.load(file)

        except (OSError, ValueError) as exc:
            raise ManifestError(
                f"Cannot read manifest: {self._manifest_path}"
            ) from exc

        if not isinstance(manifest, dict):
            raise ManifestError("Manifest must be an object")

        if manifest.get("manifest_version") != "1.0":
            raise ManifestError(
                "Unsupported manifest version"
            )

        if manifest.get("system") != "FindWay VIRS":
            raise ManifestError("Invalid manifest system")

        if manifest.get("offline_mode") is not True:
            raise ManifestError(
                "VIRS requires an offline model manifest"
            )

        models = manifest.get("models")

        if not isinstance(models, dict) or not models:
            raise ManifestError(
                "Manifest contains no registered models"
            )

        return manifest

    # --------------------------------------------------------
    # SECURE LOCAL PATH RESOLUTION
    # --------------------------------------------------------

    def _resolve_local_path(
        self,
        relative_path: str,
    ) -> Path:
        """Prevent absolute paths and directory traversal."""

        if not isinstance(relative_path, str):
            raise ManifestError("Invalid artifact path")

        candidate = Path(relative_path)

        if not relative_path or candidate.is_absolute():
            raise ManifestError(
                "Artifact path must be relative"
            )

        resolved = (
            self._models_dir / candidate
        ).resolve()

        if not resolved.is_relative_to(self._models_dir):
            raise ManifestError(
                "Artifact path escapes VIRS model directory"
            )

        return resolved

    # --------------------------------------------------------
    # CHECKSUM VERIFICATION
    # --------------------------------------------------------

    @staticmethod
    def calculate_sha256(path: Path) -> str:
        """Calculate SHA-256 without loading a file into RAM."""

        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _verify_checksum(
        self,
        artifact: ModelArtifact,
    ) -> None:
        """Verify the registered model checkpoint."""

        try:
            actual = self.calculate_sha256(artifact.path)

        except OSError as exc:
            raise ModelIntegrityError(
                f"Cannot read artifact: {artifact.model_id}"
            ) from exc

        if actual != artifact.sha256:
            raise ModelIntegrityError(
                f"SHA-256 mismatch: {artifact.model_id}"
            )

    # --------------------------------------------------------
    # ARTIFACT RESOLUTION
    # --------------------------------------------------------

    def resolve_artifact(
        self,
        model_id: str,
    ) -> ModelArtifact:
        """Resolve and validate a registered local artifact."""

        with self._lock:

            entry = self._manifest["models"].get(model_id)

            if entry is None:
                raise ModelNotRegisteredError(model_id)

            if not isinstance(entry, dict):
                raise ManifestError(
                    f"Invalid model entry: {model_id}"
                )

            if entry.get("status") != "ready":
                raise ModelNotReadyError(
                    f"Model is not ready: {model_id}"
                )

            required_fields = (
                "version",
                "framework",
                "architecture",
                "task",
                "path",
                "sha256",
            )

            for field in required_fields:
                value = entry.get(field)

                if not isinstance(value, str) or not value:
                    raise ManifestError(
                        f"{model_id}: invalid field {field}"
                    )

            checksum = entry["sha256"]

            if not re.fullmatch(r"[a-f0-9]{64}", checksum):
                raise ManifestError(
                    f"Invalid SHA-256: {model_id}"
                )

            path = self._resolve_local_path(entry["path"])

            if not path.is_file():
                raise ModelNotReadyError(
                    f"Checkpoint missing: {path}"
                )

            source_path = None
            source_revision = entry.get("source_revision")

            if entry.get("source_path") is not None:

                source_path = self._resolve_local_path(
                    entry["source_path"]
                )

                if not source_path.is_dir():
                    raise ModelNotReadyError(
                        f"Local model source missing: {source_path}"
                    )

                if (
                    not isinstance(source_revision, str)
                    or not re.fullmatch(
                        r"[a-f0-9]{40}",
                        source_revision,
                    )
                ):
                    raise ManifestError(
                        f"Invalid source revision: {model_id}"
                    )

            dimensions = entry.get("dimensions")

            if dimensions is not None:
                if type(dimensions) is not int or dimensions <= 0:
                    raise ManifestError(
                        f"Invalid embedding dimensions: {model_id}"
                    )

            artifact = ModelArtifact(
                model_id=model_id,
                version=entry["version"],
                framework=entry["framework"],
                architecture=entry["architecture"],
                task=entry["task"],
                path=path,
                sha256=checksum,
                source_path=source_path,
                source_revision=source_revision,
                dimensions=dimensions,
            )

            if self._config.runtime.verify_checksums:
                self._verify_checksum(artifact)

            return artifact

    # --------------------------------------------------------
    # LOADER REGISTRATION
    # --------------------------------------------------------

    def register_loader(
        self,
        model_id: str,
        loader: ModelLoader,
    ) -> None:
        """Register a model-specific initialization function."""

        with self._lock:

            if model_id not in self._manifest["models"]:
                raise ModelNotRegisteredError(model_id)

            if not callable(loader):
                raise TypeError("Model loader must be callable")

            if model_id in self._loaders:
                raise RegistryError(
                    f"Loader already registered: {model_id}"
                )

            self._loaders[model_id] = loader

    # --------------------------------------------------------
    # LAZY MODEL INITIALIZATION
    # --------------------------------------------------------

    def get_model(self, model_id: str) -> Any:
        """Initialize once and return the cached model."""

        with self._lock:

            if model_id in self._models:
                return self._models[model_id]

            artifact = self.resolve_artifact(model_id)

            loader = self._loaders.get(model_id)

            if loader is None:
                raise ModelLoadError(
                    f"No loader registered: {model_id}"
                )

            try:
                model = loader(artifact)

                if model is None:
                    raise ModelLoadError(
                        "Loader returned no model"
                    )

            except Exception as exc:
                raise ModelLoadError(
                    f"Model initialization failed: {model_id}"
                ) from exc

            # Cache only successful initialization.
            self._models[model_id] = model
            self._artifacts[model_id] = artifact

            return model

    # --------------------------------------------------------
    # MODEL METADATA
    # --------------------------------------------------------

    def get_artifact(self, model_id: str) -> ModelArtifact:
        """Return metadata associated with a loaded model."""

        with self._lock:

            if model_id not in self._artifacts:
                raise ModelNotReadyError(
                    f"Model is not loaded: {model_id}"
                )

            return self._artifacts[model_id]

    # --------------------------------------------------------
    # REGISTRY STATUS
    # --------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Return lightweight registry diagnostics."""

        with self._lock:

            return {
                "device": self._config.runtime.device,
                "offline_mode": self._config.runtime.offline_mode,
                "registered_models": sorted(
                    self._manifest["models"]
                ),
                "registered_loaders": sorted(
                    self._loaders
                ),
                "loaded_models": sorted(
                    self._models
                ),
            }
