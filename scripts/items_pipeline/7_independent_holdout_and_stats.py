import json
import os
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
POLICY_CFG_PATH = ROOT / "models/items/policy_thresholds.json"
CALIB_REPORT_PATH = ROOT / "runs/detect/items_sentinel_v1/calibration_audit_report.json"
TEST_IMG_DIR = ROOT / "data/item_features/test/images"
OUT_PATH = ROOT / "runs/detect/items_sentinel_v1/independent_holdout_stats.json"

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
THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def collect_images(folder: Path, limit: int, seed: int) -> list[Path]:
    if not folder.exists():
        return []
    files = sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS])
    rng = random.Random(seed)
    if len(files) > limit:
        return sorted(rng.sample(files, limit))
    return files


def infer_detections(model: YOLO, paths: list[Path], min_conf: float = 0.15):
    all_dets = []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = model.predict(source=rgb, imgsz=512, conf=min_conf, iou=0.50, device="cpu", verbose=False)[0]
        frame_dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            for cid, conf in zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                frame_dets.append((int(cid), float(conf)))
        all_dets.append(frame_dets)
    return all_dets


def eval_fp_rate(dets_list: list[list[tuple]], thresholds: dict[int, float]) -> dict:
    n = len(dets_list)
    any_fp = 0
    per_cls = {c: 0 for c in CLASS_NAMES}
    for dets in dets_list:
        triggered = {c for c, conf in dets if conf >= thresholds[c]}
        if triggered:
            any_fp += 1
        for c in triggered:
            per_cls[c] += 1
    ci_low, ci_high = wilson_ci(any_fp, n)
    return {
        "n_frames": n,
        "global_fp_frames": any_fp,
        "global_fp_rate_pct": round((any_fp / max(1, n)) * 100.0, 2),
        "global_fp_wilson_95ci_pct": [ci_low, ci_high],
        "per_class_fp_rate_pct": {
            CLASS_NAMES[c]: round((per_cls[c] / max(1, n)) * 100.0, 2) for c in CLASS_NAMES
        },
    }


def main():
    policy_cfg = json.loads(POLICY_CFG_PATH.read_text(encoding="utf-8"))
    frozen_thresholds = {int(k): v["conf"] for k, v in policy_cfg["classes"].items()}
    uniform_thresholds = {c: 0.25 for c in CLASS_NAMES}

    model = YOLO(str(ROOT / policy_cfg["model_weights"]))

    # 1. Стратифицированная 5-фолдовая кросс-валидация на 249 кадрах (Cat/Dog/Horse)
    calib_items = []
    for dom in ["Cat", "Dog", "Horse"]:
        for p in sorted((ROOT / "data" / dom).rglob("*")):
            if p.suffix.lower() in IMG_EXTS:
                calib_items.append((dom, p))
    rng = random.Random(42)
    rng.shuffle(calib_items)
    calib_dets = infer_detections(model, [p for _, p in calib_items], min_conf=0.15)

    folds = [[] for _ in range(5)]
    for idx, dets in enumerate(calib_dets):
        folds[idx % 5].append(dets)

    oof_uniform_fp = 0
    oof_calibrated_fp = 0
    oof_total = 0
    fold_selected_taus = []

    for k in range(5):
        train_dets = [d for i, f in enumerate(folds) if i != k for d in f]
        val_dets = folds[k]
        # Подбор порогов угроз строго на 4 фолдах (FP_neg <= 1.0%)
        learned_tau = dict(uniform_thresholds)
        for c in THREAT_CLASSES:
            chosen = 0.70
            for t in THRESHOLDS:
                fp_c = sum(1 for dets in train_dets if any(cid == c and conf >= t for cid, conf in dets))
                if (fp_c / max(1, len(train_dets))) <= 0.01:
                    chosen = t
                    break
            learned_tau[c] = chosen
        fold_selected_taus.append({CLASS_NAMES[c]: learned_tau[c] for c in THREAT_CLASSES})

        oof_total += len(val_dets)
        oof_uniform_fp += sum(1 for dets in val_dets if any(conf >= 0.25 for _, conf in dets))
        oof_calibrated_fp += sum(1 for dets in val_dets if any(conf >= learned_tau[cid] for cid, conf in dets))

    # 2. Внешний независимый hold-out тест (150 cat_features + 150 dog_features)
    ext_cat = collect_images(ROOT / "data/cat_features", limit=150, seed=101)
    ext_dog = collect_images(ROOT / "data/dog_features", limit=150, seed=101)
    ext_paths = ext_cat + ext_dog
    ext_dets = infer_detections(model, ext_paths, min_conf=0.15)

    ext_uniform = eval_fp_rate(ext_dets, uniform_thresholds)
    ext_frozen = eval_fp_rate(ext_dets, frozen_thresholds)

    # 3. Статистика повторных замеров латентности (5 warm-up + 5 прогонов x 50 кадров)
    bench_paths = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])[:50]
    bench_rgbs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in bench_paths]
    for rgb in bench_rgbs[:5]:
        model.predict(source=rgb, imgsz=512, conf=0.25, iou=0.50, device="cpu", verbose=False)

    run_means = []
    all_frame_ms = []
    for _ in range(5):
        pass_ms = []
        for rgb in bench_rgbs:
            t0 = time.perf_counter()
            model.predict(source=rgb, imgsz=512, conf=0.25, iou=0.50, device="cpu", verbose=False)
            dt = (time.perf_counter() - t0) * 1000.0
            pass_ms.append(dt)
            all_frame_ms.append(dt)
        run_means.append(float(np.mean(pass_ms)))

    arr_all = np.array(all_frame_ms)
    q25, q50, q75 = np.percentile(arr_all, [25, 50, 75])

    report = {
        "environment": {
            "torch_num_threads": torch.get_num_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "default"),
            "warmup_frames": 5,
            "timed_runs": 5,
            "frames_per_run": len(bench_rgbs),
        },
        "latency_repeated_in_memory_ms": {
            "run_means_ms": [round(x, 2) for x in run_means],
            "mean_across_runs_ms": round(float(np.mean(run_means)), 2),
            "sd_across_runs_ms": round(float(np.std(run_means, ddof=1)), 2),
            "median_p50_ms": round(float(q50), 2),
            "iqr_ms": round(float(q75 - q25), 2),
            "p95_ms": round(float(np.percentile(arr_all, 95)), 2),
        },
        "five_fold_cv_hard_negatives_n249": {
            "n_frames": oof_total,
            "oof_uniform_fp_frames": oof_uniform_fp,
            "oof_uniform_fp_rate_pct": round((oof_uniform_fp / max(1, oof_total)) * 100.0, 2),
            "oof_uniform_wilson_95ci_pct": list(wilson_ci(oof_uniform_fp, oof_total)),
            "oof_calibrated_fp_frames": oof_calibrated_fp,
            "oof_calibrated_fp_rate_pct": round((oof_calibrated_fp / max(1, oof_total)) * 100.0, 2),
            "oof_calibrated_wilson_95ci_pct": list(wilson_ci(oof_calibrated_fp, oof_total)),
            "fold_selected_threat_thresholds": fold_selected_taus,
        },
        "independent_external_holdout": {
            "sources": {"cat_features": len(ext_cat), "dog_features": len(ext_dog)},
            "uniform_tau_025": ext_uniform,
            "frozen_policy_thresholds": ext_frozen,
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== 5-FOLD OUT-OF-SAMPLE CV (n=249) ===")
    print(json.dumps(report["five_fold_cv_hard_negatives_n249"], indent=2))
    print("\n=== INDEPENDENT EXTERNAL HOLD-OUT (n=300 unseen frames) ===")
    print(json.dumps(report["independent_external_holdout"], indent=2))
    print("\n=== REPEATED IN-MEMORY LATENCY STATS ===")
    print(json.dumps(report["latency_repeated_in_memory_ms"], indent=2))
    print(f"\n✅ Сохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
