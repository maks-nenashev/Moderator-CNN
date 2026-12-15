import asyncio
import logging
from functools import partial
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from app.services.item_pipeline_service import ItemPipelineService

logger = logging.getLogger(__name__)
router = APIRouter()
_item_service: ItemPipelineService | None = None


def get_item_service() -> ItemPipelineService:
    global _item_service
    if _item_service is not None:
        return _item_service
    try:
        from app.main import item_service
        if item_service is not None:
            _item_service = item_service
            return _item_service
    except ImportError:
        pass
    _item_service = ItemPipelineService()
    return _item_service


@router.post("/items/analyze")
async def analyze_item_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(get_item_service().analyze_image, image_bytes))
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))
    except Exception as e:
        logger.error(f"❌ [FASTAPI /items/analyze] Error: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/items/verify-pair")
async def verify_item_pair(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    try:
        bytes_a, bytes_b = await file_a.read(), await file_b.read()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(get_item_service().verify_pair, bytes_a, bytes_b))
    except Exception as e:
        logger.error(f"❌ [FASTAPI /items/verify-pair] Error: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
