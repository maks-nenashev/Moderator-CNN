import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
MODEL_PATH = ROOT / "models/items/items_detector.pt"
MANIFEST_PATH = ROOT / "data/item_features/dataset_manifest.json"
TEST_IMG_DIR = ROOT / "data/item_features/test/images"
TEST_LBL_DIR = ROOT / "data/item_features/test/labels"
OUT_REPORT = ROOT / "runs/detect/items_sentinel_v1/calibration_audit_report.json"

CLASS_NAMES = {
    0: "firearm_ammo",
    1: "narcotics_risk",
    2: "blade_weapon",
    3: "license_plate",
    4: "vin_frame_serial",
    5: "key_biting",
    6: "document_pii",
}
THREAT_CLASSES = {0, 1, 2}
PII_CLASSES = {3, 4, 5, 6}
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gt_boxes(lbl_path: Path):
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((cls_id, [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]))
    return boxes


def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def sample_hard_negatives(max_per_dir: int = 200, seed: int = 42):
    rng = random.Random(seed)
    sampled = []
    counts = {}
    for domain in ["Cat", "Dog", "Horse"]:
        d_path = ROOT / "data" / domain
        if not d_path.exists():
            counts[domain] = 0
            continue
        files = sorted([p for p in d_path.rglob("*") if p.suffix.lower() in IMG_EXTS])
        if len(files) > max_per_dir:
            files = rng.sample(files, max_per_dir)
        counts[domain] = len(files)
        sampled.extend([(domain, p) for p in files])
    return sampled, counts


def run_inference(model: YOLO, image_paths: list[Path]):
    preds_by_img = []
    latencies_ms = []
    for p in image_paths:
        t0 = time.perf_counter()
        res = model.predict(
            source=str(p),
            imgsz=512,
            conf=0.01,
            iou=0.50,
            device="cpu",
            verbose=False,
        )[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxyn = res.boxes.xyxyn.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for box, conf, cls_id in zip(xyxyn, confs, clss):
                dets.append((int(cls_id), float(conf), box.tolist()))
        preds_by_img.append(dets)
    return preds_by_img, latencies_ms


def main():
    assert MODEL_PATH.exists(), f"Не найден файл весов: {MODEL_PATH}"
    model = YOLO(str(MODEL_PATH))

    test_images = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    test_gts = [load_gt_boxes(TEST_LBL_DIR / f"{p.stem}.txt") for p in test_images]

    neg_items, neg_domain_counts = sample_hard_negatives(max_per_dir=200, seed=42)
    neg_images = [p for _, p in neg_items]

    print(f"Инференс test ({len(test_images)} кадров) + hard_negatives ({len(neg_images)} кадров)...")
    test_preds, lat_test = run_inference(model, test_images)
    neg_preds, lat_neg = run_inference(model, neg_images)
    all_lat = np.array(lat_test + lat_neg)

    sweep = {c: {} for c in CLASS_NAMES}
    neg_global_fp = {}

    for tau in THRESHOLDS:
        # 1. Hard negatives audit
        fp_any_frames = 0
        fp_cls_frames = {c: 0 for c in CLASS_NAMES}
        for dets in neg_preds:
            active_classes = {c for c, conf, _ in dets if conf >= tau}
            if active_classes:
                fp_any_frames += 1
            for c in active_classes:
                fp_cls_frames[c] += 1

        neg_global_fp[f"{tau:.2f}"] = {
            "fp_frames": fp_any_frames,
            "total_frames": len(neg_images),
            "fp_rate": round(fp_any_frames / max(1, len(neg_images)), 4),
        }

        # 2. Test set per-class TP/FP/FN
        for c in CLASS_NAMES:
            tp = 0
            fp_t = 0
            fn = 0
            for gts, dets in zip(test_gts, test_preds):
                gt_c = [b for cid, b in gts if cid == c]
                pred_c = sorted(
                    [(conf, b) for cid, conf, b in dets if cid == c and conf >= tau],
                    key=lambda x: x[0],
                    reverse=True,
                )
                matched = [False] * len(gt_c)
                for _, p_box in pred_c:
                    best_iou = 0.0
                    best_idx = -1
                    for idx, g_box in enumerate(gt_c):
                        if matched[idx]:
                            continue
                        iou_val = compute_iou(p_box, g_box)
                        if iou_val > best_iou:
                            best_iou = iou_val
                            best_idx = idx
                    if best_iou >= 0.50 and best_idx >= 0:
                        matched[best_idx] = True
                        tp += 1
                    else:
                        fp_t += 1
                fn += sum(1 for m in matched if not m)

            prec = tp / (tp + fp_t) if (tp + fp_t) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            neg_fp_rate = fp_cls_frames[c] / max(1, len(neg_images))

            sweep[c][f"{tau:.2f}"] = {
                "tp": tp,
                "fp_test": fp_t,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "neg_fp_frames": fp_cls_frames[c],
                "neg_fp_rate": round(neg_fp_rate, 4),
            }

    # 3. Выбор оптимальных асимметричных порогов для policy-layer
    recommendations = {}
    for c, cname in CLASS_NAMES.items():
        candidates = []
        for tau in THRESHOLDS:
            m = sweep[c][f"{tau:.2f}"]
            if c in THREAT_CLASSES:
                if m["neg_fp_rate"] <= 0.01 and m["precision"] >= 0.90:
                    candidates.append((tau, m))
            else:
                if m["precision"] >= 0.80:
                    candidates.append((tau, m))

        if candidates:
            best_tau, best_m = max(candidates, key=lambda x: (x[1]["recall"], x[1]["f1"]))
        else:
            best_tau = max(THRESHOLDS, key=lambda t: sweep[c][f"{t:.2f}"]["f1"])
            best_m = sweep[c][f"{best_tau:.2f}"]

        recommendations[cname] = {
            "class_id": c,
            "policy_group": "threat_block_review" if c in THREAT_CLASSES else "pii_auto_blur",
            "default_025": sweep[c]["0.25"],
            "recommended_tau": best_tau,
            "at_recommended_tau": best_m,
        }

    manifest_sha = sha256_file(MANIFEST_PATH) if MANIFEST_PATH.exists() else None
    report = {
        "weights_path": str(MODEL_PATH),
        "weights_sha256": sha256_file(MODEL_PATH),
        "dataset_manifest_sha256": manifest_sha,
        "latency_cpu_ms": {
            "total_frames": int(len(all_lat)),
            "mean": round(float(np.mean(all_lat)), 2),
            "p50": round(float(np.percentile(all_lat, 50)), 2),
            "p95": round(float(np.percentile(all_lat, 95)), 2),
        },
        "hard_negatives_summary": {
            "domain_counts": neg_domain_counts,
            "total_frames": len(neg_images),
            "global_fp_by_threshold": neg_global_fp,
        },
        "policy_threshold_recommendations": recommendations,
        "per_class_sweep": {CLASS_NAMES[c]: sweep[c] for c in CLASS_NAMES},
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== LATENCY (CPU, 512x512) ===")
    print(json.dumps(report["latency_cpu_ms"], indent=2))

    print("\n=== HARD NEGATIVES GLOBAL FP RATE ===")
    for t in ["0.10", "0.15", "0.20", "0.25", "0.30", "0.40", "0.50"]:
        g = neg_global_fp[t]
        print(f"tau={t}: {g['fp_frames']}/{g['total_frames']} ({g['fp_rate']*100:.2f}%)")

    print("\n=== POLICY CALIBRATION SUMMARY (DEFAULT 0.25 -> RECOMMENDED) ===")
    for cname, rec in recommendations.items():
        d = rec["default_025"]
        r = rec["at_recommended_tau"]
        print(
            f"{cname:18s} [{rec['policy_group']:19s}] | "
            f"0.25: P={d['precision']:.3f} R={d['recall']:.3f} FP_neg={d['neg_fp_rate']*100:.2f}% -> "
            f"tau={rec['recommended_tau']:.2f}: P={r['precision']:.3f} R={r['recall']:.3f} FP_neg={r['neg_fp_rate']*100:.2f}%"
        )
    print(f"\nОтчёт сохранён: {OUT_REPORT}")


if __name__ == "__main__":
    main()
