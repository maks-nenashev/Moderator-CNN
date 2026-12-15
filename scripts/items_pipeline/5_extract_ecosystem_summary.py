import hashlib
import json
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
OUT_PATH = ROOT / "runs/detect/items_sentinel_v1/ecosystem_summary.json"


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def bench_yolo(model_path: Path, sample_images: list[Path]) -> dict:
    if not model_path.is_file():
        return {"exists": False}
    model = YOLO(str(model_path))
    lats = []
    # Прогрев
    if sample_images:
        model.predict(source=str(sample_images[0]), imgsz=512, device="cpu", verbose=False)
    for p in sample_images:
        t0 = time.perf_counter()
        model.predict(source=str(p), imgsz=512, device="cpu", verbose=False)
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lats) if lats else np.array([0.0])
    return {
        "exists": True,
        "file": str(model_path.relative_to(ROOT)),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "sha256_prefix": sha256_short(model_path),
        "n_classes": len(model.names),
        "classes": model.names,
        "cpu_ms_mean": round(float(np.mean(arr)), 2),
        "cpu_ms_p50": round(float(np.percentile(arr, 50)), 2),
        "cpu_ms_p95": round(float(np.percentile(arr, 95)), 2),
    }


def main():
    # Собираем 30 тестовых изображений для единого бенчмарка задержек
    test_imgs = sorted((ROOT / "data/item_features/test/images").glob("*.jpg"))[:30]

    branches = {
        "items_security_pii": bench_yolo(ROOT / "models/items/items_detector.pt", test_imgs),
        "cat_detector": bench_yolo(ROOT / "models/cat/cat_yolo.pt", test_imgs),
        "dog_detector": bench_yolo(ROOT / "models/dog/dog_yolo_dual.pt", test_imgs),
        "horse_detector": bench_yolo(ROOT / "models/horse/horse_yolo.pt", test_imgs),
        "horse_head_detector": bench_yolo(ROOT / "models/horse/yolov8_horse_head.pt", test_imgs),
    }

    # Поиск сохранённых JSON-метрик по другим веткам
    existing_metrics = {}
    for p in sorted(ROOT.rglob("*metrics*.json")) + sorted(ROOT.rglob("*report*.json")):
        if "runs/detect/val" in str(p):
            continue
        try:
            existing_metrics[str(p.relative_to(ROOT))] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Размер моделей ArcFace buffalo_s
    buffalo_dir = ROOT / "models/human/buffalo_s"
    if not buffalo_dir.exists():
        buffalo_dir = ROOT / "models/human/models/buffalo_s"
    arcface_size_mb = 0.0
    if buffalo_dir.exists():
        arcface_size_mb = round(
            sum(f.stat().st_size for f in buffalo_dir.glob("*.onnx")) / (1024 * 1024), 2
        )

    summary = {
        "yolo_branches": branches,
        "arcface_buffalo_s_size_mb": arcface_size_mb,
        "found_metric_files": list(existing_metrics.keys()),
        "existing_metrics_preview": existing_metrics,
    }

    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== YOLO BRANCHES BENCHMARK (30 frames, CPU 512x512) ===")
    print(json.dumps(branches, indent=2, ensure_ascii=False))
    print(f"\nArcFace buffalo_s total ONNX size: {arcface_size_mb} MB")
    print(f"Found metric JSONs: {list(existing_metrics.keys())}")
    print(f"✅ Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
