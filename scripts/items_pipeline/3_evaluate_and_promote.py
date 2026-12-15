import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from ultralytics import YOLO

BASE_DIR = Path("/home/maks/Moderator-CNN")
DATA_YAML = BASE_DIR / "data/item_features/items_data.yaml"
MODELS_DIR = BASE_DIR / "models/items"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Evaluate ITMS Sentinel and promote weights")
    ap.add_argument("--run-name", type=str, default="items_sentinel_v1")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--min-map50", type=float, default=0.50)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    best_pt = BASE_DIR / "runs/detect" / args.run_name / "weights/best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Веса не найдены: {best_pt}")

    test_imgs = list((BASE_DIR / "data/item_features/test/images").glob("*"))
    eval_split = "test" if test_imgs else "val"

    model = YOLO(str(best_pt))
    metrics = model.val(data=str(DATA_YAML), split=eval_split, imgsz=args.imgsz, device=args.device, verbose=False)

    # Замер False Positives на пустых hard_negatives в eval_split
    eval_img_dir = BASE_DIR / "data/item_features" / eval_split / "images"
    eval_lbl_dir = BASE_DIR / "data/item_features" / eval_split / "labels"
    empty_frames, fp_frames = 0, 0
    for img_p in eval_img_dir.glob("*"):
        lbl_p = eval_lbl_dir / f"{img_p.stem}.txt"
        if lbl_p.is_file() and not lbl_p.read_text(encoding="utf-8").strip():
            empty_frames += 1
            pred = model.predict(str(img_p), conf=0.55, verbose=False)[0]
            if len(pred.boxes) > 0:
                fp_frames += 1

    map50 = round(float(metrics.box.map50), 4)
    map50_95 = round(float(metrics.box.map), 4)
    per_class = {}
    for idx, cls_name in model.names.items():
        if idx < len(metrics.box.ap50):
            per_class[cls_name] = {
                "ap50": round(float(metrics.box.ap50[idx]), 4),
                "precision": round(float(metrics.box.p[idx]), 4),
                "recall": round(float(metrics.box.r[idx]), 4),
            }

    versioned_pt = MODELS_DIR / f"{args.run_name}.pt"
    shutil.copy2(best_pt, versioned_pt)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "eval_split": eval_split,
        "weights_sha256": sha256_file(versioned_pt),
        "overall": {"mAP50": map50, "mAP50_95": map50_95, "precision": round(float(metrics.box.mp), 4), "recall": round(float(metrics.box.mr), 4)},
        "hard_negatives_audit": {"empty_frames": empty_frames, "false_positive_frames": fp_frames},
        "per_class": per_class,
    }
    (MODELS_DIR / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    active_pt = MODELS_DIR / "items_detector.pt"
    if map50 >= args.min_map50 or args.force:
        if active_pt.is_file():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(active_pt, MODELS_DIR / "archive" / f"items_detector_{ts}.pt")
        shutil.copy2(versioned_pt, active_pt)
        print(f"✅ Promotion выполнен: {versioned_pt} -> {active_pt} (mAP50={map50})")
    else:
        print(f"⚠️ Promotion отклонён: mAP50={map50} < порога {args.min_map50}. Прод-детектор не изменён.")


if __name__ == "__main__":
    main()
