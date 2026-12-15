import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
MODEL_PATH = ROOT / "models/items/items_detector.pt"
VAL_IMG_DIR = ROOT / "data/item_features/val/images"
VAL_LBL_DIR = ROOT / "data/item_features/val/labels"
TEST_IMG_DIR = ROOT / "data/item_features/test/images"
RUN_DIR = ROOT / "runs/detect/items_sentinel_v1"

CLASS_NAMES = {
    0: "firearm_ammo",
    1: "narcotics_risk",
    2: "blade_weapon",
    3: "license_plate",
    4: "vin_frame_serial",
    5: "key_biting",
    6: "document_pii",
}
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / max(1e-9, a1 + a2 - inter)


def load_gt_boxes(lbl_path: Path) -> list[tuple[int, np.ndarray]]:
    if not lbl_path.exists():
        return []
    gts = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        xyxy = np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)
        gts.append((cid, xyxy))
    return gts


def main():
    print("=== 1. ARTIFACT & SHA-256 CHECK ===")
    print(f"items_detector.pt SHA-256: {sha256_file(MODEL_PATH)}")
    for p in sorted((ROOT / "models/items").glob("*")):
        print(f"  model file: {p.name} ({p.stat().st_size / 1e6:.2f} MB)")
    for p in sorted((ROOT / "scripts/items_pipeline").glob("*")):
        print(f"  script: {p.name}")

    print("\n=== 2. VALIDATION SET (n=695) PRECISION / RECALL SWEEP ===")
    val_imgs = sorted([p for p in VAL_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    model = YOLO(str(MODEL_PATH))

    records = []
    val_shapes = []
    for img_p in val_imgs:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        val_shapes.append((w, h))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = model.predict(source=rgb, imgsz=512, conf=0.20, iou=0.50, device="cpu", verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for cid, conf, xyxyn in zip(
                res.boxes.cls.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.xyxyn.cpu().numpy(),
            ):
                preds.append((int(cid), float(conf), xyxyn.astype(np.float32)))
        gts = load_gt_boxes(VAL_LBL_DIR / f"{img_p.stem}.txt")
        records.append((gts, preds))

    print(f"Evaluated val frames: {len(records)}")
    for cid, cname in CLASS_NAMES.items():
        print(f"\nClass {cid} ({cname}):")
        for tau in THRESHOLDS:
            tp = fp = fn = 0
            for gts, preds in records:
                gt_c = [b for c, b in gts if c == cid]
                pred_c = sorted([(conf, b) for c, conf, b in preds if c == cid and conf >= tau], key=lambda x: -x[0])
                matched = [False] * len(gt_c)
                for _, pb in pred_c:
                    best_iou = 0.0
                    best_j = -1
                    for j, gb in enumerate(gt_c):
                        if not matched[j]:
                            iou = box_iou(pb, gb)
                            if iou >= 0.50 and iou > best_iou:
                                best_iou = iou
                                best_j = j
                    if best_j >= 0:
                        matched[best_j] = True
                        tp += 1
                    else:
                        fp += 1
                fn += sum(1 for m in matched if not m)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            flag = "OK(>=0.80/0.75)" if (prec >= 0.80 and rec >= 0.75) else ""
            print(f"  tau={tau:.2f} -> Prec={prec:.4f}, Rec={rec:.4f} (TP={tp}, FP={fp}, FN={fn}) {flag}")

    print("\n=== 3. LATENCY REPORTS & RESOLUTION COMPARISON ===")
    test_imgs = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    test_shapes = [cv2.imread(str(p)).shape[:2][::-1] for p in test_imgs if cv2.imread(str(p)) is not None]
    if test_shapes:
        arr50 = np.array(test_shapes[:50])
        arr233 = np.array(test_shapes)
        print(f"Test[:50] mean WxH: {arr50[:,0].mean():.0f}x{arr50[:,1].mean():.0f}")
        print(f"Test[:233] mean WxH: {arr233[:,0].mean():.0f}x{arr233[:,1].mean():.0f}")
    for jf in sorted(RUN_DIR.glob("*.json")):
        print(f"  Report file: {jf.name}")


if __name__ == "__main__":
    main()
