"""FindWay VIRS startup diagnostics.

Displays runtime configuration without loading
models or initializing the inference pipeline.
"""

from app.items.config import (
    DEFAULT_CONFIG,
    CATEGORY_CONFIGS,
    SYSTEM_NAME,
    SYSTEM_VERSION,
)


def print_virs_banner() -> None:
    """Display the registered VIRS configuration."""

    config = DEFAULT_CONFIG

    separator = "=" * 64

    print(f"\n{separator}")
    print(f"  {SYSTEM_NAME.upper()} v{SYSTEM_VERSION}")
    print(separator)

    fields = {
        "Runtime": "Registered",
        "Initialization": "Lazy",
        "Detector": config.detection.model_id,
        "Embedding": config.embedding.architecture,
        "Dimensions": config.embedding.dimensions,
        "Verification": "SIFT + RANSAC",
        "Categories": ", ".join(CATEGORY_CONFIGS),
        "Device": config.runtime.device.upper(),
        "Offline mode": config.runtime.offline_mode,
        "Concurrency": config.runtime.max_concurrent_inference,
        "API prefix": "/api/v1/items",
        "Identity match": (
            "Disabled"
            if config.bicycle.identity_threshold is None
            else "Configured"
        ),
    }

    for name, value in fields.items():
        print(f"  {name:<16}: {value}")

    print(separator)
    print("  ✅ VIRS Router: Registered")
    print(f"{separator}\n", flush=True)
