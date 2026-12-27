import logging
import hashlib
import io
import os
import threading
from pathlib import Path
import torch

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = BASE_DIR / "weights"
MODELS_DIR = BASE_DIR / "models"


class ModelRegistry:
    _lock = threading.Lock()
    _dinov2 = None
    _mobile_sam_predictor = None
    _loftr = None
    _equine_metric_adapter = None
    _device: str | None = None

    @classmethod
    def get_device(cls) -> str:
        if cls._device is None:
            cls._device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls._device

    @classmethod
    def get_dinov2(cls):
        if cls._dinov2 is not None:
            return cls._dinov2
        with cls._lock:
            if cls._dinov2 is not None:
                return cls._dinov2
            device = cls.get_device()
            hub_dir = next((p for p in [
                BASE_DIR / "weights" / "hub" / "facebookresearch_dinov2_main",
                Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")),
            ] if p.exists()), None)
            if hub_dir is None:
                raise FileNotFoundError("Локальный репозиторий DINOv2 не найден")
            weights_path = next((p for p in [
                WEIGHTS_DIR / "checkpoints" / "dinov2_vits14_pretrain.pth",
                Path("/app/weights/checkpoints/dinov2_vits14_pretrain.pth"),
            ] if p.exists()), None)
            if weights_path is None:
                raise FileNotFoundError("Локальный чекпоинт dinov2_vits14_pretrain.pth не найден")
            model = torch.hub.load(str(hub_dir), "dinov2_vits14", source="local", pretrained=False)
            model.load_state_dict(torch.load(str(weights_path), map_location=device))
            model.to(device).eval()
            for p in model.parameters():
                p.requires_grad = False
            cls._dinov2 = model
            logger.info(f"✅ [ModelRegistry] DINOv2 ViT-S/14 загружен из {weights_path}")
            return cls._dinov2

    @classmethod
    def get_mobile_sam_predictor(cls):
        if cls._mobile_sam_predictor is not None:
            return cls._mobile_sam_predictor
        with cls._lock:
            if cls._mobile_sam_predictor is not None:
                return cls._mobile_sam_predictor
            from mobile_sam import SamPredictor, sam_model_registry
            device = cls.get_device()
            sam_path = next((p for p in [
                Path(os.getenv("MOBILE_SAM_PATH", "")),
                MODELS_DIR / "shared" / "mobile_sam.pt",
                MODELS_DIR / "horse" / "mobile_sam.pt",
            ] if str(p) and p.is_file()), None)
            if sam_path is None:
                raise FileNotFoundError("Локальный чекпоинт MobileSAM не найден")
            sam = sam_model_registry["vit_t"](checkpoint=str(sam_path))
            sam.to(device=device).eval()
            cls._mobile_sam_predictor = SamPredictor(sam)
            logger.info(f"✅ [ModelRegistry] MobileSAM загружен из {sam_path}")
            return cls._mobile_sam_predictor

    # ========================================================
    # OFFLINE LOFTR MATCHER
    # ========================================================

    @classmethod
    def get_loftr(cls):

        if cls._loftr is not None:
            return cls._loftr

        with cls._lock:

            if cls._loftr is not None:
                return cls._loftr

            from kornia.feature import LoFTR

            device = cls.get_device()

            checkpoint_path = (
                WEIGHTS_DIR / "checkpoints" / "loftr_outdoor.ckpt"
            )

            expected_sha256 = (
                "21f5bec5968178e8bc8b7633441836fe5"
                "de4f47d861dd2cd7dc38e271b0479ec"
            )

            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    "Local LoFTR checkpoint unavailable"
                )

            max_checkpoint_bytes = 256 * 1024 * 1024

            with checkpoint_path.open("rb") as file:
                payload = file.read(
                    max_checkpoint_bytes + 1
                )

            if len(payload) > max_checkpoint_bytes:
                raise RuntimeError(
                    "LoFTR checkpoint exceeds size limit"
                )

            actual_sha256 = hashlib.sha256(
                payload
            ).hexdigest()

            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    "LoFTR checkpoint SHA-256 mismatch"
                )

            checkpoint = torch.load(
                io.BytesIO(payload),
                map_location="cpu",
                weights_only=True,
            )

            matcher = LoFTR(pretrained=None)

            matcher.load_state_dict(
                checkpoint.get("state_dict", checkpoint),
                strict=True,
            )

            matcher.to(device)
            matcher.eval()
            matcher.requires_grad_(False)

            cls._loftr = matcher

            logger.info(
                "[ModelRegistry] Verified offline LoFTR loaded"
            )

            return cls._loftr


    # ========================================================
    # EQUINE METRIC ADAPTER M01
    # ========================================================

    @classmethod
    def get_equine_metric_adapter(cls):
        """
        Thread-safe lazy initialization of the Equine M01 adapter.

        The model is loaded exactly once per process on success.
        Checkpoint verification is delegated to the offline loader.
        Failed initialization is never cached.
        """

        if cls._equine_metric_adapter is not None:
            return cls._equine_metric_adapter

        with cls._lock:

            if cls._equine_metric_adapter is not None:
                return cls._equine_metric_adapter

            from app.services.horse_metric_adapter import (
                MODEL_VERSION,
                load_equine_metric_adapter,
            )

            adapter = load_equine_metric_adapter()

            cls._equine_metric_adapter = adapter

            logger.info(
                "[ModelRegistry] Equine Metric Adapter loaded: %s",
                MODEL_VERSION,
            )

            return cls._equine_metric_adapter

