import logging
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

    @classmethod
    def get_loftr(cls):
        if cls._loftr is not None:
            return cls._loftr
        with cls._lock:
            if cls._loftr is not None:
                return cls._loftr
            from kornia.feature import LoFTR
            device = cls.get_device()
            local_ckpt = next((p for p in [
                WEIGHTS_DIR / "checkpoints" / "loftr_outdoor.ckpt",
                Path(os.path.expanduser("~/.cache/torch/hub/checkpoints/loftr_outdoor.ckpt")),
            ] if p.is_file()), None)
            if local_ckpt is not None:
                matcher = LoFTR(pretrained=None)
                ckpt = torch.load(str(local_ckpt), map_location="cpu")
                matcher.load_state_dict(ckpt.get("state_dict", ckpt))
            else:
                matcher = LoFTR(pretrained="outdoor")
            cls._loftr = matcher.to(device).eval()
            return cls._loftr
