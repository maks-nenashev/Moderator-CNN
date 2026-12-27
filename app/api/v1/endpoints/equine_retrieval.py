"""
FindWay — Equine M01 Retrieval API.

Feature-gated, bounded request processing.
Returns embeddings only, never automatic identity decisions.
"""

import asyncio
import io
import logging
import os
import threading

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
)

from PIL import Image, UnidentifiedImageError


from app.services.horse_model_profile import (
    MODEL_SIGNATURES,
)


logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================
# RUNTIME CONFIGURATION
# ============================================================

FEATURE_FLAG = "FINDWAY_EQUINE_M01_ENABLED"

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

# At most one new retrieval request per process.
RETRIEVAL_GATE = threading.BoundedSemaphore(1)


# ============================================================
# FEATURE FLAG
# ============================================================

def is_enabled():

    return os.getenv(FEATURE_FLAG, "0") == "1"


# ============================================================
# EXISTING RUNTIME RESOLUTION
# ============================================================

def get_horse_runtime():

    from app.main import horse_service

    if horse_service is None:
        raise HTTPException(
            status_code=503,
            detail="Horse runtime unavailable",
        )

    # Do not initialize any additional heavy models.
    return horse_service


# ============================================================
# IMAGE VALIDATION
# ============================================================

def decode_image(payload: bytes):

    try:

        with Image.open(io.BytesIO(payload)) as source:

            if source.format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format",
                )

            if (
                source.width * source.height
                > MAX_IMAGE_PIXELS
            ):
                raise HTTPException(
                    status_code=413,
                    detail="Image pixel limit exceeded",
                )

            if getattr(source, "n_frames", 1) != 1:
                raise HTTPException(
                    status_code=415,
                    detail="Animated images are unsupported",
                )

            return source.convert("RGB")

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail="Image pixel limit exceeded",
        )

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="Invalid image",
        )


# ============================================================
# SYNCHRONOUS INFERENCE WORKER
# ============================================================

def process_retrieval(payload: bytes):

    try:

        image = decode_image(payload)

        runtime = get_horse_runtime()

        signatures = getattr(
            runtime, 'retrieval_model_signatures', None
        )

        if signatures != MODEL_SIGNATURES:
            raise HTTPException(
                status_code=503,
                detail="Equine model profile unavailable",
            )

        result = runtime.extract_retrieval(image)

        bbox = None

        if result.bbox is not None:

            x1, y1, x2, y2 = result.bbox

            bbox = {
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
            }

        return {
            "status": result.status,
            "decision": "EMBEDDINGS_ONLY",
            "roi_policy": result.roi_policy,
            "bbox": bbox,
            "detector_confidence": result.confidence,
            "embeddings": {
                namespace: {
                    "dimension": 384,
                    "model_signature": signatures[namespace],
                    "vector": vector.tolist(),
                }
                for namespace, vector
                in result.embeddings.items()
            },
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Equine retrieval inference failed"
        )

        raise HTTPException(
            status_code=503,
            detail="Equine retrieval unavailable",
        )

    finally:
        RETRIEVAL_GATE.release()


# ============================================================
# HTTP ENDPOINT
# ============================================================

@router.post("/horse/retrieval/m01")
async def extract_equine_embeddings(
    file: UploadFile = File(...),
):

    # Disabled unless explicitly enabled.
    if not is_enabled():
        raise HTTPException(
            status_code=404,
            detail="Not found",
        )

    # Do not create an unbounded inference queue.
    if not RETRIEVAL_GATE.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail="Equine retrieval busy",
            headers={"Retry-After": "1"},
        )

    handed_off = False

    try:

        payload = await file.read(
            MAX_IMAGE_BYTES + 1
        )

        if len(payload) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image payload limit exceeded",
            )

        if not payload:
            raise HTTPException(
                status_code=422,
                detail="Empty image",
            )

        loop = asyncio.get_running_loop()

        future = loop.run_in_executor(
            None,
            process_retrieval,
            payload,
        )

        handed_off = True

        # On client cancellation, keep admission occupied
        # until the real inference worker finishes.
        return await asyncio.shield(future)

    finally:

        if not handed_off:
            RETRIEVAL_GATE.release()
