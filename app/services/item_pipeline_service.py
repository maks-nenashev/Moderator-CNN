import base64
import io
import logging
import os
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from app.core.model_registry import MODELS_DIR, ModelRegistry

logger = logging.getLogger(__name__)
DEFAULT_ITEMS_YOLO_PATH = MODELS_DIR / "items" / "items_detector.pt"

HAZARD_BLOCK_CLASSES = {"firearm_ammo", "narcotics_risk", "gun", "pistol", "rifle"}
HAZARD_REVIEW_CLASSES = {"blade_weapon", "knife", "scissors"}
PII_REDACT_CLASSES = {"license_plate", "vin_frame_serial", "key_biting", "document_pii"}
CLASS_NORMALIZATION = {
    "knife": "blade_weapon", "scissors": "blade_weapon",
    "gun": "firearm_ammo", "pistol": "firearm_ammo", "rifle": "firearm_ammo",
}
MAX_PII_AREA_RATIO = 0.25


class ItemPipelineService:
    def __init__(self, detector_path: str | Path | None = None, loftr_threshold: int = 16):
        self.device = ModelRegistry.get_device()
        self.loftr_threshold = loftr_threshold
        resolved_yolo = Path(detector_path or os.getenv("ITEMS_YOLO_PATH", DEFAULT_ITEMS_YOLO_PATH))
        self.detector = None
        if resolved_yolo.is_file():
            from ultralytics import YOLO
            self.detector = YOLO(str(resolved_yolo))
            logger.info(f"✅ [ItemPipeline] YOLOv8 загружен из {resolved_yolo}")
        else:
            logger.warning(f"⚠️ [ItemPipeline] Веса не найдены в {resolved_yolo} (режим fail-closed)")

        self.dino_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def analyze_image(self, image_bytes: bytes, hazard_conf: float = 0.65, pii_conf: float = 0.55, use_sam: bool = True) -> dict:
        if self.detector is None:
            return {"status": "detector_unavailable", "policy_hint": "review", "sanitized": False, "oversized_pii_review": False, "detections": [], "redacted_classes": [], "embedding": None}

        t0 = time.perf_counter()
        try:
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        except Exception as e:
            raise ValueError(f"Invalid image format: {e}")

        img_w, img_h = pil_img.size
        img_area = float(max(1, img_w * img_h))

        t_yolo_start = time.perf_counter()
        results = self.detector(pil_img, conf=min(hazard_conf, pii_conf), verbose=False)
        boxes, names = results[0].boxes, results[0].names

        detections, pii_boxes, foreground_boxes = [], [], []
        policy_hint, oversized_pii = "approve", False

        for box in boxes:
            cls_id = int(box.cls[0])
            raw_label = str(names.get(cls_id, cls_id)).lower().strip()
            norm_label = CLASS_NORMALIZATION.get(raw_label, raw_label)
            conf = round(float(box.conf[0]), 4)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            if w == 0 or h == 0:
                continue

            area_ratio = round((w * h) / img_area, 4)
            det = {"class": norm_label, "raw_class": raw_label, "confidence": conf, "bbox": {"x": x1, "y": y1, "w": w, "h": h}, "area_ratio": area_ratio}

            if norm_label in HAZARD_BLOCK_CLASSES and conf >= hazard_conf:
                det["role"] = "hazard_block"
                detections.append(det)
                policy_hint = "block"
            elif norm_label in HAZARD_REVIEW_CLASSES and conf >= hazard_conf:
                det["role"] = "hazard_review"
                detections.append(det)
                if policy_hint != "block":
                    policy_hint = "review"
            elif norm_label in PII_REDACT_CLASSES and conf >= pii_conf:
                det["role"] = "pii"
                detections.append(det)
                if area_ratio > MAX_PII_AREA_RATIO:
                    oversized_pii = True
                    if policy_hint != "block":
                        policy_hint = "review"
                else:
                    pii_boxes.append((norm_label, x1, y1, x2, y2))
            else:
                det["role"] = "object"
                detections.append(det)
                foreground_boxes.append((conf, x1, y1, x2, y2))

        t_yolo_ms = (time.perf_counter() - t_yolo_start) * 1000.0
        if policy_hint == "block" or oversized_pii:
            return {"status": "policy_flagged", "policy_hint": policy_hint, "sanitized": False, "oversized_pii_review": oversized_pii, "detections": detections, "redacted_classes": [], "sanitized_image_base64": None, "embedding": None, "breakdown_ms": {"yolo": round(t_yolo_ms, 1), "total": round((time.perf_counter() - t0) * 1000.0, 1)}}

        t_san_start = time.perf_counter()
        working_np = np.array(pil_img)
        sanitized, redacted_classes, sanitized_b64 = False, [], None

        if pii_boxes:
            for norm_label, x1, y1, x2, y2 in pii_boxes:
                bw, bh = x2 - x1, y2 - y1
                mx, my = int(bw * 0.10), int(bh * 0.10)
                rx1, ry1, rx2, ry2 = max(0, x1 - mx), max(0, y1 - my), min(img_w, x2 + mx), min(img_h, y2 + my)
                roi = working_np[ry1:ry2, rx1:rx2]
                if roi.size > 0:
                    kw = max(15, ((rx2 - rx1) // 3) | 1)
                    kh = max(15, ((ry2 - ry1) // 3) | 1)
                    blurred = cv2.GaussianBlur(roi, (kw, kh), 0)
                    small = cv2.resize(blurred, (max(2, (rx2 - rx1) // 8), max(2, (ry2 - ry1) // 8)), interpolation=cv2.INTER_LINEAR)
                    working_np[ry1:ry2, rx1:rx2] = cv2.resize(small, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
                    sanitized = True
                    redacted_classes.append(norm_label)
            if sanitized:
                buf = io.BytesIO()
                Image.fromarray(working_np).save(buf, format="JPEG", quality=90, optimize=True)
                sanitized_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        t_san_ms = (time.perf_counter() - t_san_start) * 1000.0
        t_emb_start = time.perf_counter()
        primary_bbox, primary_conf = {"x": 0, "y": 0, "w": img_w, "h": img_h}, 1.0

        if foreground_boxes:
            primary_conf, fx1, fy1, fx2, fy2 = max(foreground_boxes, key=lambda item: item[0])
            primary_bbox = {"x": fx1, "y": fy1, "w": fx2 - fx1, "h": fy2 - fy1}
            target_np = working_np[fy1:fy2, fx1:fx2]
        else:
            target_np = working_np

        if use_sam and target_np.shape[0] >= 32 and target_np.shape[1] >= 32:
            try:
                predictor = ModelRegistry.get_mobile_sam_predictor()
                th, tw, _ = target_np.shape
                predictor.set_image(target_np)
                masks, _, _ = predictor.predict(point_coords=np.array([[tw // 2, th // 2]]), point_labels=np.array([1]), multimask_output=False)
                mask = cv2.GaussianBlur(masks[0].astype(np.float32), (11, 11), 0)[..., None]
                target_np = (target_np * mask).astype(np.uint8)
            except Exception as sam_err:
                logger.warning(f"⚠️ [ItemPipeline] MobileSAM fallback: {sam_err}")

        dinov2 = ModelRegistry.get_dinov2()
        tensor = self.dino_transform(Image.fromarray(target_np)).unsqueeze(0).to(self.device)
        _, _, ht, wt = tensor.shape
        if ht % 14 != 0 or wt % 14 != 0:
            tensor = F.interpolate(tensor, size=(((ht + 13) // 14) * 14, ((wt + 13) // 14) * 14), mode="bilinear", align_corners=False)
        emb = F.normalize(dinov2(tensor), p=2, dim=1).squeeze(0).cpu().numpy().tolist()
        t_emb_ms = (time.perf_counter() - t_emb_start) * 1000.0

        return {
            "status": "success", "policy_hint": policy_hint, "sanitized": sanitized, "oversized_pii_review": False,
            "detections": detections, "redacted_classes": sorted(set(redacted_classes)),
            "sanitized_image_base64": sanitized_b64, "embedding": emb, "bbox": primary_bbox,
            "confidence": round(primary_conf, 4),
            "breakdown_ms": {"yolo": round(t_yolo_ms, 1), "sanitize": round(t_san_ms, 1), "embed": round(t_emb_ms, 1), "total": round((time.perf_counter() - t0) * 1000.0, 1)},
        }

    @torch.inference_mode()
    def verify_pair(self, bytes_a: bytes, bytes_b: bytes) -> dict:
        matcher = ModelRegistry.get_loftr()
        tf = T.Compose([T.Resize((384, 384)), T.ToTensor()])
        t0 = tf(ImageOps.exif_transpose(Image.open(io.BytesIO(bytes_a)).convert("L"))).unsqueeze(0).to(self.device)
        t1 = tf(ImageOps.exif_transpose(Image.open(io.BytesIO(bytes_b)).convert("L"))).unsqueeze(0).to(self.device)
        corr = matcher({"image0": t0, "image1": t1})
        valid = corr["confidence"].cpu().numpy() > 0.25
        pts0, pts1 = corr["keypoints0"].cpu().numpy()[valid], corr["keypoints1"].cpu().numpy()[valid]
        if len(pts0) < 4:
            return {"status": "NO_MATCH", "inliers_count": 0, "threshold": self.loftr_threshold}
        _, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0)
        inliers = int(mask.sum()) if mask is not None else 0
        return {"status": "MATCH" if inliers >= self.loftr_threshold else "NO_MATCH", "inliers_count": inliers, "threshold": self.loftr_threshold}
