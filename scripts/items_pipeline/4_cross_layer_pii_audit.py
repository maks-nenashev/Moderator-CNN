import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
sys.path.insert(0, str(ROOT))

from app.core.model_registry import ModelRegistry

POLICY_CFG_PATH = ROOT / "models/items/policy_thresholds.json"
TEST_IMG_DIR = ROOT / "data/item_features/test/images"
TEST_LBL_DIR = ROOT / "data/item_features/test/labels"
OUT_REPORT = ROOT / "runs/detect/items_sentinel_v1/cross_layer_pii_audit.json"

PII_CLASS_IDS = {3, 4, 5, 6}
MAX_PII_AREA_RATIO = 0.25
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_gt_pii_boxes(lbl_path: Path, img_w: int, img_h: int):
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in PII_CLASS_IDS:
            continue
        cx, cy, w, h = map(float, parts[1:5])
        x1 = max(0, int((cx - w / 2.0) * img_w))
        y1 = max(0, int((cy - h / 2.0) * img_h))
        x2 = min(img_w, int((cx + w / 2.0) * img_w))
        y2 = min(img_h, int((cy + h / 2.0) * img_h))
        if x2 > x1 and y2 > y1:
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def apply_redaction(img_np: np.ndarray, boxes: list[tuple], mode: str) -> tuple[np.ndarray, float]:
    """Возвращает отретушированное изображение и долю перекрытой площади (union area ratio)."""
    out = img_np.copy()
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for _, x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * 0.10), int(bh * 0.10)
        rx1, ry1 = max(0, x1 - mx), max(0, y1 - my)
        rx2, ry2 = min(w, x2 + mx), min(h, y2 + my)
        roi = out[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        mask[ry1:ry2, rx1:rx2] = 1

        if mode == "gaussian_blur":
            kw = max(15, ((rx2 - rx1) // 3) | 1)
            kh = max(15, ((ry2 - ry1) // 3) | 1)
            out[ry1:ry2, rx1:rx2] = cv2.GaussianBlur(roi, (kw, kh), 0)
        elif mode == "hybrid_prod":
            kw = max(15, ((rx2 - rx1) // 3) | 1)
            kh = max(15, ((ry2 - ry1) // 3) | 1)
            blurred = cv2.GaussianBlur(roi, (kw, kh), 0)
            small = cv2.resize(
                blurred,
                (max(2, (rx2 - rx1) // 8), max(2, (ry2 - ry1) // 8)),
                interpolation=cv2.INTER_LINEAR,
            )
            out[ry1:ry2, rx1:rx2] = cv2.resize(
                small, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST
            )
        elif mode == "solid_black":
            out[ry1:ry2, rx1:rx2] = 0

    area_ratio = float(mask.sum()) / float(max(1, h * w))
    return out, area_ratio


class DinoExtractor:
    def __init__(self, use_sam: bool = False):
        self.device = ModelRegistry.get_device()
        self.model = ModelRegistry.get_dinov2()
        self.use_sam = use_sam
        self.predictor = ModelRegistry.get_mobile_sam_predictor() if use_sam else None
        self.tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def extract(self, img_np: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        target_np = img_np
        if self.use_sam and self.predictor is not None and target_np.shape[0] >= 32 and target_np.shape[1] >= 32:
            th, tw, _ = target_np.shape
            self.predictor.set_image(target_np)
            masks, _, _ = self.predictor.predict(
                point_coords=np.array([[tw // 2, th // 2]]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
            mask = cv2.GaussianBlur(masks[0].astype(np.float32), (11, 11), 0)[..., None]
            target_np = (target_np * mask).astype(np.uint8)

        tensor = self.tf(Image.fromarray(target_np)).unsqueeze(0).to(self.device)
        emb = F.normalize(self.model(tensor), p=2, dim=1).squeeze(0).cpu().numpy()
        ms = (time.perf_counter() - t0) * 1000.0
        return emb, ms


def init_offline_arcface():
    try:
        from insightface.app import FaceAnalysis
        local_human = ROOT / "models/human"
        if (local_human / "buffalo_s").exists():
            app = FaceAnalysis(name="buffalo_s", root=str(local_human), providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            return app, "buffalo_s (local)"
        home_l = Path.home() / ".insightface/models/buffalo_l"
        if home_l.exists():
            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            return app, "buffalo_l (local)"
    except Exception as e:
        print(f"⚠️ ArcFace пропущен: {e}")
    return None, None


def init_offline_loftr():
    ckpt_candidates = [
        ROOT / "weights/checkpoints/loftr_outdoor.ckpt",
        Path.home() / ".cache/torch/hub/checkpoints/loftr_outdoor.ckpt",
    ]
    if any(p.is_file() for p in ckpt_candidates):
        try:
            return ModelRegistry.get_loftr()
        except Exception as e:
            print(f"⚠️ LoFTR пропущен: {e}")
    return None


@torch.inference_mode()
def compute_loftr_inliers(matcher, img_a_np: np.ndarray, img_b_np: np.ndarray) -> int:
    g0 = cv2.cvtColor(cv2.resize(img_a_np, (384, 384)), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(cv2.resize(img_b_np, (384, 384)), cv2.COLOR_RGB2GRAY)
    t0 = torch.from_numpy(g0).float().div(255.0)[None, None]
    t1 = torch.from_numpy(g1).float().div(255.0)[None, None]
    corr = matcher({"image0": t0, "image1": t1})
    valid = corr["confidence"].cpu().numpy() > 0.25
    pts0 = corr["keypoints0"].cpu().numpy()[valid]
    pts1 = corr["keypoints1"].cpu().numpy()[valid]
    if len(pts0) < 4:
        return 0
    _, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0)
    return int(mask.sum()) if mask is not None else 0


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.array(vals)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
    }


def main():
    policy_cfg = json.loads(POLICY_CFG_PATH.read_text(encoding="utf-8"))
    class_thresholds = {int(k): v["conf"] for k, v in policy_cfg["classes"].items()}
    min_conf = min(class_thresholds.values())

    yolo = YOLO(str(ROOT / policy_cfg["model_weights"]))
    dino_plain = DinoExtractor(use_sam=False)
    dino_sam = DinoExtractor(use_sam=True)
    face_app, face_model_name = init_offline_arcface()
    loftr_matcher = init_offline_loftr()

    test_images = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    print(f"Запуск сквозного аудита на {len(test_images)} изображениях test...")

    lat_yolo, lat_sanitize, lat_dino_plain, lat_dino_sam, lat_arcface = [], [], [], [], []
    gallery_raw_plain = []
    gallery_raw_sam = []

    records = []
    for p in test_images:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        # Stage 1: YOLOv8s с асимметричными порогами policy_thresholds.json
        t0 = time.perf_counter()
        res = yolo.predict(source=rgb, imgsz=512, conf=min_conf, iou=0.50, device="cpu", verbose=False)[0]
        lat_yolo.append((time.perf_counter() - t0) * 1000.0)

        pred_pii = []
        pred_hazards = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cid in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
            ):
                c = int(cid)
                if float(conf) >= class_thresholds[c]:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        if c in PII_CLASS_IDS:
                            pred_pii.append((c, x1, y1, x2, y2))
                        else:
                            pred_hazards.append((c, float(conf)))

        gt_pii = load_gt_pii_boxes(TEST_LBL_DIR / f"{p.stem}.txt", w, h)

        # Stage 3a & 3b: Raw DINOv2 embeddings
        emb_plain, ms_p = dino_plain.extract(rgb)
        emb_sam, ms_s = dino_sam.extract(rgb)
        lat_dino_plain.append(ms_p)
        lat_dino_sam.append(ms_s)
        gallery_raw_plain.append(emb_plain)
        gallery_raw_sam.append(emb_sam)

        records.append({
            "path": p,
            "rgb": rgb,
            "bgr": bgr,
            "pred_pii": pred_pii,
            "gt_pii": gt_pii,
            "pred_hazards": pred_hazards,
            "emb_plain": emb_plain,
            "emb_sam": emb_sam,
        })

    gal_plain_mat = np.stack(gallery_raw_plain, axis=0)
    gal_sam_mat = np.stack(gallery_raw_sam, axis=0)

    modes = ["gaussian_blur", "hybrid_prod", "solid_black"]
    eval_sources = ["pred_pii", "gt_pii"]
    results_matrix = {src: {m: [] for m in modes} for src in eval_sources}
    loftr_inliers_prod = []
    arcface_cos_sims = []

    for idx, rec in enumerate(records):
        rgb = rec["rgb"]
        for src in eval_sources:
            boxes = rec[src]
            if not boxes:
                continue
            for mode in modes:
                t_s = time.perf_counter()
                san_rgb, area_ratio = apply_redaction(rgb, boxes, mode)
                if src == "pred_pii" and mode == "hybrid_prod":
                    lat_sanitize.append((time.perf_counter() - t_s) * 1000.0)

                q_plain, _ = dino_plain.extract(san_rgb)
                q_sam, _ = dino_sam.extract(san_rgb)

                cos_plain = float(np.dot(rec["emb_plain"], q_plain))
                cos_sam = float(np.dot(rec["emb_sam"], q_sam))

                sims_plain = gal_plain_mat @ q_plain
                rank_plain = int(np.sum(sims_plain > sims_plain[idx])) + 1

                sims_sam = gal_sam_mat @ q_sam
                rank_sam = int(np.sum(sims_sam > sims_sam[idx])) + 1

                results_matrix[src][mode].append({
                    "area_ratio": area_ratio,
                    "oversized_guard": area_ratio > MAX_PII_AREA_RATIO,
                    "cos_plain": cos_plain,
                    "cos_sam": cos_sam,
                    "rank_plain": rank_plain,
                    "rank_sam": rank_sam,
                })

                if src == "pred_pii" and mode == "hybrid_prod" and loftr_matcher is not None:
                    inliers = compute_loftr_inliers(loftr_matcher, rgb, san_rgb)
                    loftr_inliers_prod.append({"area_ratio": area_ratio, "inliers": inliers})

        # ArcFace audit на кадрах с лицами (например, document_pii с фото владельца)
        if face_app is not None and rec["pred_pii"]:
            t_f = time.perf_counter()
            faces_raw = face_app.get(rec["bgr"])
            lat_arcface.append((time.perf_counter() - t_f) * 1000.0)
            if faces_raw:
                san_rgb, area_ratio = apply_redaction(rgb, rec["pred_pii"], "hybrid_prod")
                san_bgr = cv2.cvtColor(san_rgb, cv2.COLOR_RGB2BGR)
                faces_san = face_app.get(san_bgr)
                if faces_san:
                    # Берем самое уверенное лицо на кадре
                    f0 = max(faces_raw, key=lambda x: float(x.det_score))
                    f1 = max(faces_san, key=lambda x: float(x.det_score))
                    e0 = f0.embedding / (np.linalg.norm(f0.embedding) + 1e-8)
                    e1 = f1.embedding / (np.linalg.norm(f1.embedding) + 1e-8)
                    arcface_cos_sims.append({
                        "file": rec["path"].name,
                        "area_ratio": round(area_ratio, 4),
                        "cos_sim": round(float(np.dot(e0, e1)), 4),
                    })

    # Агрегация таблиц
    summary = {
        "policy_schema_version": policy_cfg["schema_version"],
        "weights_sha256": policy_cfg["weights_sha256"],
        "total_test_images": len(records),
        "images_with_pred_pii": sum(1 for r in records if r["pred_pii"]),
        "images_with_gt_pii": sum(1 for r in records if r["gt_pii"]),
        "latency_breakdown_cpu_ms": {
            "stage1_yolov8s": summarize_ms(lat_yolo),
            "stage2_hybrid_redaction": summarize_ms(lat_sanitize),
            "stage3a_dinov2_plain": summarize_ms(lat_dino_plain),
            "stage3b_mobilesam_plus_dinov2": summarize_ms(lat_dino_sam),
            "stage3c_arcface": summarize_ms(lat_arcface),
        },
        "ablation_by_redaction_mode": {},
        "occlusion_stratification_prod_pred_pii": {},
        "loftr_verification": {
            "enabled": loftr_matcher is not None,
            "tested_pairs": len(loftr_inliers_prod),
            "mean_inliers": round(float(np.mean([x["inliers"] for x in loftr_inliers_prod])), 2) if loftr_inliers_prod else None,
            "match_rate_ge_16": round(float(np.mean([1.0 if x["inliers"] >= 16 else 0.0 for x in loftr_inliers_prod])), 4) if loftr_inliers_prod else None,
        },
        "arcface_audit": {
            "model": face_model_name,
            "faces_detected_on_pii_frames": len(arcface_cos_sims),
            "faces_retained_after_redaction": len(arcface_cos_sims),
            "mean_cos_sim": round(float(np.mean([x["cos_sim"] for x in arcface_cos_sims])), 4) if arcface_cos_sims else None,
            "samples": arcface_cos_sims[:10],
        },
    }

    for src in eval_sources:
        summary["ablation_by_redaction_mode"][src] = {}
        for mode in modes:
            rows = results_matrix[src][mode]
            if not rows:
                continue
            # Фильтр штатного режима (где площадь PII <= 25%) и полный набор
            allowed = [r for r in rows if not r["oversized_guard"]]
            summary["ablation_by_redaction_mode"][src][mode] = {
                "n_total": len(rows),
                "n_within_25pct_guard": len(allowed),
                "all_cos_plain_mean": round(float(np.mean([r["cos_plain"] for r in rows])), 4),
                "all_cos_plain_p05": round(float(np.percentile([r["cos_plain"] for r in rows], 5)), 4),
                "all_recall1_plain": round(float(np.mean([1.0 if r["rank_plain"] == 1 else 0.0 for r in rows])), 4),
                "all_recall5_plain": round(float(np.mean([1.0 if r["rank_plain"] <= 5 else 0.0 for r in rows])), 4),
                "all_recall1_sam": round(float(np.mean([1.0 if r["rank_sam"] == 1 else 0.0 for r in rows])), 4),
                "guarded_cos_plain_mean": round(float(np.mean([r["cos_plain"] for r in allowed])), 4) if allowed else None,
                "guarded_recall1_plain": round(float(np.mean([1.0 if r["rank_plain"] == 1 else 0.0 for r in allowed])), 4) if allowed else None,
                "guarded_recall1_sam": round(float(np.mean([1.0 if r["rank_sam"] == 1 else 0.0 for r in allowed])), 4) if allowed else None,
            }

    # Стратификация по корзинам перекрытия площади для боевого режима (pred_pii + hybrid_prod)
    buckets = [
        ("lt_5pct", 0.0, 0.05),
        ("5_to_15pct", 0.05, 0.15),
        ("15_to_25pct", 0.15, 0.25),
        ("gt_25pct_oversized_guard", 0.25, 1.01),
    ]
    prod_rows = results_matrix["pred_pii"]["hybrid_prod"]
    for bname, low, high in buckets:
        sub = [r for r in prod_rows if low <= r["area_ratio"] < high]
        summary["occlusion_stratification_prod_pred_pii"][bname] = {
            "count": len(sub),
            "cos_plain_mean": round(float(np.mean([r["cos_plain"] for r in sub])), 4) if sub else None,
            "cos_sam_mean": round(float(np.mean([r["cos_sam"] for r in sub])), 4) if sub else None,
            "recall1_plain": round(float(np.mean([1.0 if r["rank_plain"] == 1 else 0.0 for r in sub])), 4) if sub else None,
            "recall1_sam": round(float(np.mean([1.0 if r["rank_sam"] == 1 else 0.0 for r in sub])), 4) if sub else None,
        }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== END-TO-END CPU LATENCY BREAKDOWN (ms) ===")
    print(json.dumps(summary["latency_breakdown_cpu_ms"], indent=2))

    print("\n=== ABLATION BY SANITIZATION MODE (pred_pii) ===")
    print(json.dumps(summary["ablation_by_redaction_mode"]["pred_pii"], indent=2))

    print("\n=== OCCLUSION AREA STRATIFICATION (hybrid_prod) ===")
    print(json.dumps(summary["occlusion_stratification_prod_pred_pii"], indent=2))

    print("\n=== LOFTR & ARCFACE AUDIT ===")
    print(json.dumps({"loftr": summary["loftr_verification"], "arcface": summary["arcface_audit"]}, indent=2))
    print(f"\n✅ Полный отчёт сохранён: {OUT_REPORT}")


if __name__ == "__main__":
    main()
