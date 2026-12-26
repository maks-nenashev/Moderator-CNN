"""FindWay VIRS — HTTP transport layer.

Responsibilities:
    - Independent runtime lifecycle
    - Liveness and readiness diagnostics
    - Bounded image payload reading
    - Inference admission control
    - Structured HTTP error mapping

Model initialization is never triggered by diagnostics.
"""

from threading import Lock
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)

from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.items.config import (
    DEFAULT_CONFIG,
    CATEGORY_CONFIGS,
    MOTORCYCLE_CONFIG,
    BAG_CONFIG,
    JEWELRY_CONFIG,
    OTHER_CONFIG,
    SCHEMA_VERSION,
    SYSTEM_NAME,
    SYSTEM_VERSION,
)

from app.items.pipeline import (
    ImageValidationError,
    PipelineBusyError,
    VIRSPipeline,
    create_virs_pipeline,
)

from app.items.runtime import (
    RuntimeUnavailableError,
    VIRSRuntime,
)

from app.items.schemas import (
    AnalyzeResponse,
    ItemCategory,
    VerifyPairResponse,
)


# ============================================================
# ROUTER CONFIGURATION
# ============================================================

router = APIRouter(
    prefix="/items",
    tags=["VIRS"],
)


# ============================================================
# INDEPENDENT RUNTIME
# ============================================================

_runtime = VIRSRuntime(
    lambda: create_virs_pipeline(
        preload_models=True,
        motorcycle_config=MOTORCYCLE_CONFIG,
        bag_config=BAG_CONFIG,
        jewelry_config=JEWELRY_CONFIG,
        other_config=OTHER_CONFIG,
    )
)

# Shared admission control for analyze and verify-pair.
_request_lock = Lock()


def get_pipeline() -> VIRSPipeline:
    """Initialize mandatory models once, then reuse the pipeline."""

    return _runtime.initialize()


# ============================================================
# REQUEST VALIDATION
# ============================================================

async def read_image(upload: UploadFile) -> bytes:
    """Read an uploaded image within the configured byte limit."""

    limit = DEFAULT_CONFIG.runtime.max_image_bytes

    if upload.size is not None and upload.size > limit:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="image_payload_too_large",
        )

    payload = await upload.read(limit + 1)

    if len(payload) > limit:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="image_payload_too_large",
        )

    if not payload:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="empty_image_payload",
        )

    return payload


def validate_category(category: ItemCategory) -> None:
    """Expose only implemented retrieval domains."""

    if category.value not in CATEGORY_CONFIGS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="unsupported_category",
        )


# ============================================================
# INFERENCE ADMISSION CONTROL
# ============================================================

def acquire_request_slot() -> None:
    """Reject concurrent inference instead of queueing it."""

    if not _request_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="virs_capacity_exceeded",
            headers={"Retry-After": "1"},
        )


def runtime_http_error(
    exc: RuntimeUnavailableError,
) -> HTTPException:
    """Translate runtime failures into stable HTTP errors."""

    code = str(exc)

    if code == "virs_initializing":
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="virs_initializing",
            headers={"Retry-After": "1"},
        )

    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="virs_initialization_failed",
    )


# ============================================================
# SYNCHRONOUS INFERENCE WORKERS
# ============================================================

def analyze_image(
    payload: bytes,
    category: ItemCategory,
) -> AnalyzeResponse:

    return get_pipeline().analyze(
        payload,
        category,
    )


def verify_images(
    payload_a: bytes,
    payload_b: bytes,
    category: ItemCategory,
) -> VerifyPairResponse:

    return get_pipeline().verify_pair(
        payload_a,
        payload_b,
        category,
    )


# ============================================================
# SERVICE DIAGNOSTICS
# ============================================================

@router.get("/health")
async def health() -> dict:
    """Liveness probe without model initialization."""

    return {
        "status": "ok",
        "system": SYSTEM_NAME,
        "system_version": SYSTEM_VERSION,
    }


@router.get(
    "/ready",
    responses={
        503: {"description": "VIRS runtime unavailable"},
    },
)
async def readiness() -> JSONResponse:
    """Inspect runtime state without triggering model loading."""

    snapshot = _runtime.snapshot()

    return JSONResponse(
        status_code=(
            status.HTTP_200_OK
            if snapshot.ready
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content={
            "system": SYSTEM_NAME,
            "system_version": SYSTEM_VERSION,
            **snapshot.to_dict(),
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/meta")
async def metadata() -> dict:
    """Expose the current inference configuration."""

    return {
        "system": SYSTEM_NAME,
        "system_version": SYSTEM_VERSION,
        "schema_version": SCHEMA_VERSION,
        "device": DEFAULT_CONFIG.runtime.device,
        "offline_mode": DEFAULT_CONFIG.runtime.offline_mode,
        "supported_categories": list(CATEGORY_CONFIGS),
        "embedding_dimensions": (
            DEFAULT_CONFIG.embedding.dimensions
        ),
        "feature_namespace": (
            DEFAULT_CONFIG.bicycle.feature_namespace
        ),
        "max_concurrent_inference": 1,
        "identity_matching_enabled": False,
        "feature_spaces": {
            category: {
                "namespace": getattr(config, category).feature_namespace,
                "dimensions": config.embedding.dimensions,
                "match_min_similarity": getattr(config, category).match_min_similarity,
            }
            for category, config in CATEGORY_CONFIGS.items()
        },
    }


# ============================================================
# SINGLE IMAGE ANALYSIS
# ============================================================

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
)
async def analyze(
    image: Annotated[UploadFile, File()],
    category: Annotated[ItemCategory, Form()],
) -> AnalyzeResponse:
    """Detect an object and extract its visual features."""

    acquired = False

    try:
        validate_category(category)

        acquire_request_slot()
        acquired = True

        payload = await read_image(image)

        return await run_in_threadpool(
            analyze_image,
            payload,
            category,
        )

    except RuntimeUnavailableError as exc:
        raise runtime_http_error(exc) from exc

    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="invalid_image",
        ) from exc

    except PipelineBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="virs_capacity_exceeded",
            headers={"Retry-After": "1"},
        ) from exc

    finally:
        if acquired:
            _request_lock.release()

        await image.close()


# ============================================================
# PAIR VERIFICATION
# ============================================================

@router.post(
    "/verify-pair",
    response_model=VerifyPairResponse,
)
async def verify_pair(
    image_a: Annotated[UploadFile, File()],
    image_b: Annotated[UploadFile, File()],
    category: Annotated[ItemCategory, Form()],
) -> VerifyPairResponse:
    """Return visual and geometric comparison evidence."""

    acquired = False

    try:
        validate_category(category)

        acquire_request_slot()
        acquired = True

        payload_a = await read_image(image_a)
        payload_b = await read_image(image_b)

        return await run_in_threadpool(
            verify_images,
            payload_a,
            payload_b,
            category,
        )

    except RuntimeUnavailableError as exc:
        raise runtime_http_error(exc) from exc

    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="invalid_image",
        ) from exc

    except PipelineBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="virs_capacity_exceeded",
            headers={"Retry-After": "1"},
        ) from exc

    finally:
        if acquired:
            _request_lock.release()

        try:
            await image_a.close()
        finally:
            await image_b.close()
