from difflib import SequenceMatcher
import json
import re
import shutil
import subprocess
import sys
import tempfile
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
OUT_REPORT = ROOT / "runs/detect/items_sentinel_v1/ocr_and_guard_audit.json"

PII_CLASS_IDS = {3, 4, 5, 6}
TEXT_PII_CLASS_IDS = {3, 4, 6}  # license_plate, vin_frame_serial, document_pii
GUARD_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def normalize_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class OfflineOCR:
    def __init__(self):
        self.backend = None
        self._engine = None

        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
            self.backend = "rapidocr_onnxruntime"
            return
        except Exception:
            pass

        if shutil.which("tesseract") is not None:
            self.backend = "tesseract_cli"
            return

        easy_dir = Path.home() / ".EasyOCR/model"
        if easy_dir.exists() and any(easy_dir.glob("*.pth")):
            try:
                import easyocr
                self._engine = easyocr.Reader(["en"], gpu=False, download_enabled=False, verbose=False)
                self.backend = "easyocr_offline"
                return
            except Exception:
                pass

    def read_alnum(self, rgb_roi: np.ndarray) -> str:
        if self.backend is None or rgb_roi.size == 0:
            return ""
        # Апскейл 2x для имитации внимательного визуального/OCR-анализа
        h, w = rgb_roi.shape[:2]
        up = cv2.resize(rgb_roi, (max(16, w * 2), max(16, h * 2)), interpolation=cv2.INTER_CUBIC)

        if self.backend == "rapidocr_onnxruntime":
            bgr = cv2.cvtColor(up, cv2.COLOR_RGB2BGR)
            res, _ = self._engine(bgr)
            if not res:
                return ""
            raw_txt = " ".join([item[1] for item in res if len(item) >= 2])
            return normalize_alnum(raw_txt)

        if self.backend == "tesseract_cli":
            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
                cv2.imwrite(tmp.name, cv2.cvtColor(up, cv2.COLOR_RGB2BGR))
                proc = subprocess.run(
                    ["tesseract", tmp.name, "stdout", "--psm", "6", "-l", "eng"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                return normalize_alnum(proc.stdout)

        if self.backend == "easyocr_offline":
            res = self._engine.readtext(up, detail=0)
            return normalize_alnum(" ".join(res))

        return ""


def unsharp_attack(rgb_roi: np.ndarray) -> np.ndarray:
    """Симуляция попытки восстановления контуров текста (Unsharp Masking)."""
    blurred = cv2.GaussianBlur(rgb_roi, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(rgb_roi, 1.8, blurred, -0.8, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def redact_roi(roi: np.ndarray, mode: str) -> np.ndarray:
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi
    if mode == "gaussian_blur":
        kw = max(15, (w // 3) | 1)
        kh = max(15, (h // 3) | 1)
        return cv2.GaussianBlur(roi, (kw, kh), 0)
    if mode == "hybrid_prod":
        kw = max(15, (w // 3) | 1)
        kh = max(15, (h // 3) | 1)
        blurred = cv2.GaussianBlur(roi, (kw, kh), 0)
        small = cv2.resize(
            blurred,
            (max(2, w // 8), max(2, h // 8)),
            interpolation=cv2.INTER_LINEAR,
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if mode == "solid_black":
        return np.zeros_like(roi)
    return roi.copy()


def apply_redaction_with_metrics(img_np: np.ndarray, boxes: list[tuple], mode: str):
    out = img_np.copy()
    h, w = out.shape[:2]
    img_area = float(max(1, h * w))
    union_mask = np.zeros((h, w), dtype=np.uint8)
    max_single_ratio = 0.0

    for _, x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        single_ratio = (bw * bh) / img_area
        if single_ratio > max_single_ratio:
            max_single_ratio = single_ratio

        mx, my = int(bw * 0.10), int(bh * 0.10)
        rx1, ry1 = max(0, x1 - mx), max(0, y1 - my)
        rx2, ry2 = min(w, x2 + mx), min(h, y2 + my)
        roi = out[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        union_mask[ry1:ry2, rx1:rx2] = 1
        out[ry1:ry2, rx1:rx2] = redact_roi(roi, mode)

    union_ratio = float(union_mask.sum()) / img_area
    return out, union_ratio, max_single_ratio


class FastDino:
    def __init__(self):
        self.device = ModelRegistry.get_device()
        self.model = ModelRegistry.get_dinov2()
        self.tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def embed(self, rgb: np.ndarray) -> np.ndarray:
        t = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        return F.normalize(self.model(t), p=2, dim=1).squeeze(0).cpu().numpy()


def main():
    t_start = time.perf_counter()
    policy_cfg = json.loads(POLICY_CFG_PATH.read_text(encoding="utf-8"))
    class_thresholds = {int(k): v["conf"] for k, v in policy_cfg["classes"].items()}
    min_conf = min(class_thresholds.values())

    yolo = YOLO(str(ROOT / policy_cfg["model_weights"]))
    dino = FastDino()
    ocr = OfflineOCR()
    print(f"OCR backend: {ocr.backend or 'NONE (будет выполнен только Area-Guard Sweep)'}")

    test_images = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    gallery_raw = []
    records = []

    for p in test_images:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        res = yolo.predict(source=rgb, imgsz=512, conf=min_conf, iou=0.50, device="cpu", verbose=False)[0]
        pred_pii = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cid in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
            ):
                c = int(cid)
                if c in PII_CLASS_IDS and float(conf) >= class_thresholds[c]:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        pred_pii.append((c, x1, y1, x2, y2))

        emb_raw = dino.embed(rgb)
        gallery_raw.append(emb_raw)
        records.append({"path": p, "rgb": rgb, "pred_pii": pred_pii, "emb_raw": emb_raw})

    gal_mat = np.stack(gallery_raw, axis=0)

    # 1. Area-Guard Sweep (10% .. 30%) + Union vs Single-Box Bug Audit
    eval_rows = {"gaussian_blur": [], "hybrid_prod": [], "solid_black": []}
    multi_box_discrepancies = []

    for idx, rec in enumerate(records):
        if not rec["pred_pii"]:
            continue
        for mode in eval_rows:
            san_rgb, union_ratio, max_single_ratio = apply_redaction_with_metrics(
                rec["rgb"], rec["pred_pii"], mode
            )
            q_emb = dino.embed(san_rgb)
            cos_sim = float(np.dot(rec["emb_raw"], q_emb))
            sims = gal_mat @ q_emb
            rank = int(np.sum(sims > sims[idx])) + 1

            eval_rows[mode].append({
                "union_ratio": union_ratio,
                "max_single_ratio": max_single_ratio,
                "cos_sim": cos_sim,
                "rank": rank,
            })

            if mode == "hybrid_prod" and len(rec["pred_pii"]) > 1:
                if max_single_ratio <= 0.25 < union_ratio:
                    multi_box_discrepancies.append({
                        "file": rec["path"].name,
                        "n_boxes": len(rec["pred_pii"]),
                        "max_single_ratio": round(max_single_ratio, 4),
                        "union_ratio": round(union_ratio, 4),
                        "cos_sim": round(cos_sim, 4),
                        "rank": rank,
                    })

    guard_sweep = {}
    total_pii_frames = len(eval_rows["hybrid_prod"])
    for thr in GUARD_THRESHOLDS:
        key = f"{int(round(thr * 100))}pct"
        guard_sweep[key] = {}
        for mode in ["gaussian_blur", "hybrid_prod", "solid_black"]:
            passed = [r for r in eval_rows[mode] if r["union_ratio"] <= thr]
            guard_sweep[key][mode] = {
                "auto_passed_n": len(passed),
                "auto_pass_rate": round(len(passed) / max(1, total_pii_frames), 4),
                "review_escalation_rate": round(1.0 - (len(passed) / max(1, total_pii_frames)), 4),
                "cos_sim_mean": round(float(np.mean([r["cos_sim"] for r in passed])), 4) if passed else None,
                "recall1": round(float(np.mean([1.0 if r["rank"] == 1 else 0.0 for r in passed])), 4) if passed else None,
                "recall5": round(float(np.mean([1.0 if r["rank"] <= 5 else 0.0 for r in passed])), 4) if passed else None,
            }

    # 2. OCR Text Reconstruction Resistance Audit
    ocr_summary = {"backend": ocr.backend, "evaluated": False}
    if ocr.backend is not None:
        attack_modes = [
            "gaussian_blur",
            "gaussian_blur_plus_sharpen",
            "hybrid_prod",
            "hybrid_prod_plus_sharpen",
            "solid_black",
        ]
        roi_results = {m: [] for m in attack_modes}
        total_text_rois = 0
        readable_raw_rois = 0

        for rec in records:
            rgb = rec["rgb"]
            h, w = rgb.shape[:2]
            for cid, x1, y1, x2, y2 in rec["pred_pii"]:
                if cid not in TEXT_PII_CLASS_IDS:
                    continue
                total_text_rois += 1
                bw, bh = x2 - x1, y2 - y1
                mx, my = int(bw * 0.10), int(bh * 0.10)
                rx1, ry1 = max(0, x1 - mx), max(0, y1 - my)
                rx2, ry2 = min(w, x2 + mx), min(h, y2 + my)
                raw_roi = rgb[ry1:ry2, rx1:rx2]
                raw_text = ocr.read_alnum(raw_roi)
                if len(raw_text) < 3:
                    continue
                readable_raw_rois += 1

                g_roi = redact_roi(raw_roi, "gaussian_blur")
                h_roi = redact_roi(raw_roi, "hybrid_prod")
                s_roi = redact_roi(raw_roi, "solid_black")

                variants = {
                    "gaussian_blur": g_roi,
                    "gaussian_blur_plus_sharpen": unsharp_attack(g_roi),
                    "hybrid_prod": h_roi,
                    "hybrid_prod_plus_sharpen": unsharp_attack(h_roi),
                    "solid_black": s_roi,
                }

                for m_name, v_roi in variants.items():
                    pred_txt = ocr.read_alnum(v_roi)
                    sim = SequenceMatcher(None, raw_text, pred_txt).ratio()
                    roi_results[m_name].append({
                        "extracted_ge3": len(pred_txt) >= 3,
                        "char_similarity": sim,
                        "leak_ge50pct": sim >= 0.50,
                    })

        mode_stats = {}
        for m_name, items in roi_results.items():
            if not items:
                continue
            mode_stats[m_name] = {
                "n_readable_raw_rois": len(items),
                "yield_ge3_alnum_rate": round(float(np.mean([1.0 if x["extracted_ge3"] else 0.0 for x in items])), 4),
                "mean_char_survival": round(float(np.mean([x["char_similarity"] for x in items])), 4),
                "partial_leak_ge50pct_rate": round(float(np.mean([1.0 if x["leak_ge50pct"] else 0.0 for x in items])), 4),
            }

        ocr_summary = {
            "backend": ocr.backend,
            "evaluated": True,
            "total_text_pii_rois": total_text_rois,
            "readable_raw_rois_ge3_chars": readable_raw_rois,
            "raw_baseline_survival": 1.0,
            "by_variant": mode_stats,
        }

    report = {
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "no_redaction_baseline": {
            "gallery_size": len(records),
            "cos_sim": 1.0,
            "recall1": 1.0,
            "recall5": 1.0,
        },
        "total_pii_frames": total_pii_frames,
        "multi_box_union_vs_single_discrepancies": {
            "count": len(multi_box_discrepancies),
            "samples": multi_box_discrepancies,
        },
        "area_guard_threshold_sweep": guard_sweep,
        "ocr_reconstruction_audit": ocr_summary,
    }

    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== AREA-GUARD THRESHOLD SWEEP (hybrid_prod vs No-Redaction=1.000) ===")
    for k, v in guard_sweep.items():
        hp = v["hybrid_prod"]
        gb = v["gaussian_blur"]
        print(
            f"Guard <= {k:5s} | AutoPass={hp['auto_pass_rate']*100:5.1f}% ({hp['auto_passed_n']:3d}/132) "
            f"Review={hp['review_escalation_rate']*100:5.1f}% | "
            f"Hybrid: CosSim={hp['cos_sim_mean']} R@1={hp['recall1']} R@5={hp['recall5']} | "
            f"Blur: R@1={gb['recall1']}"
        )

    print(f"\n=== MULTI-BOX UNION > 25% WHILE SINGLE BOX <= 25%: {len(multi_box_discrepancies)} frames ===")
    if multi_box_discrepancies:
        print(json.dumps(multi_box_discrepancies[:5], indent=2))

    print("\n=== OCR TEXT RECONSTRUCTION AUDIT ===")
    print(json.dumps(ocr_summary, indent=2))
    print(f"\n✅ Сохранено: {OUT_REPORT} (за {report['elapsed_sec']} с)")


if __name__ == "__main__":
    main()
