import hashlib
import json
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

ROOT = Path.home() / "Moderator-CNN"
MODEL_PATH = ROOT / "models/items/items_detector.pt"
POLICY_CFG_PATH = ROOT / "models/items/policy_thresholds.json"
CALIB_REPORT_PATH = ROOT / "runs/detect/items_sentinel_v1/calibration_audit_report.json"
DATA_DIR = ROOT / "data/item_features"
TEST_IMG_DIR = DATA_DIR / "test/images"
OUT_PATH = ROOT / "runs/detect/items_sentinel_v1/e2e_trace_and_dedup_audit.json"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PII_CLASSES = {3, 4, 5, 6}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def sanitize_box_hybrid(img: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    px1 = max(0, int(round(x1 - 0.10 * bw)))
    py1 = max(0, int(round(y1 - 0.10 * bh)))
    px2 = min(w, int(round(x2 + 0.10 * bw)))
    py2 = min(h, int(round(y2 + 0.10 * bh)))
    roi = img[py1:py2, px1:px2]
    if roi.size == 0:
        return img
    rh, rw = roi.shape[:2]
    diag = int((rw**2 + rh**2) ** 0.5)
    k = max(15, (diag // 3) | 1)
    blurred = cv2.GaussianBlur(roi, (k, k), 0)
    small_w = max(1, rw // 8)
    small_h = max(1, rh // 8)
    down = cv2.resize(blurred, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(down, (rw, rh), interpolation=cv2.INTER_NEAREST)
    img[py1:py2, px1:px2] = up
    return img


def find_domain_images(domain_key: str) -> list[Path]:
    candidates = [
        ROOT / "data" / domain_key,
        ROOT / "data/pets" / domain_key,
        ROOT / "data/biometrics" / domain_key,
    ]
    for c in candidates:
        if c.exists():
            return sorted([p for p in c.rglob("*") if p.suffix.lower() in IMG_EXTS])
    found = sorted([p for p in (ROOT / "data").rglob("*") if domain_key in p.parts and p.suffix.lower() in IMG_EXTS])
    return found


def main():
    print("=== 1. DEDUPLICATION AUDIT (EXTERNAL HOLD-OUT n=300 vs CALIBRATION & SENTINEL) ===")
    cat_all = find_domain_images("cat_features")
    dog_all = find_domain_images("dog_features")
    rng = random.Random(101)
    ext_cat = rng.sample(cat_all, min(150, len(cat_all)))
    ext_dog = rng.sample(dog_all, min(150, len(dog_all)))
    ext_paths = ext_cat + ext_dog

    # Collect sentinel dataset (train + val + test = 4627)
    sentinel_paths = []
    for split in ("train", "val", "test"):
        sdir = DATA_DIR / split / "images"
        if sdir.exists():
            sentinel_paths.extend(sorted([p for p in sdir.iterdir() if p.suffix.lower() in IMG_EXTS]))

    # Collect calibration pool (249) from report if available, else search
    calib_paths = []
    if CALIB_REPORT_PATH.exists():
        rep = json.loads(CALIB_REPORT_PATH.read_text(encoding="utf-8"))
        for k in ("evaluated_files", "image_paths", "files"):
            if k in rep and isinstance(rep[k], list):
                calib_paths = [Path(x) for x in rep[k] if Path(x).exists()]
                break
    if not calib_paths:
        for dname in ("Cat", "Dog", "Horse", "cat", "dog", "horse"):
            ddir = ROOT / "data" / dname
            if ddir.exists():
                calib_paths.extend(sorted([p for p in ddir.rglob("*") if p.suffix.lower() in IMG_EXTS]))

    ref_paths = sentinel_paths + calib_paths
    ref_sha = set()
    ref_dhash = []
    for p in ref_paths:
        raw = p.read_bytes()
        ref_sha.add(sha256_bytes(raw))
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            ref_dhash.append(compute_dhash(bgr))

    exact_dups = 0
    near_dups_le4 = 0
    ext_sha_seen = set()
    internal_ext_dups = 0
    for p in ext_paths:
        raw = p.read_bytes()
        h_sha = sha256_bytes(raw)
        if h_sha in ext_sha_seen:
            internal_ext_dups += 1
        ext_sha_seen.add(h_sha)
        if h_sha in ref_sha:
            exact_dups += 1
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            dh = compute_dhash(bgr)
            if any(hamming_dist(dh, rdh) <= 4 for rdh in ref_dhash):
                near_dups_le4 += 1

    dedup_stats = {
        "external_holdout_count": len(ext_paths),
        "reference_sentinel_count": len(sentinel_paths),
        "reference_calibration_count": len(calib_paths),
        "exact_sha256_overlap": exact_dups,
        "perceptual_dhash_hamming_le4_overlap": near_dups_le4,
        "internal_external_sha256_duplicates": internal_ext_dups,
    }
    print(json.dumps(dedup_stats, indent=2))

    print("\n=== 2. CONTINUOUS END-TO-END FAST-PATH LATENCY TRACE (n=132 PII FRAMES) ===")
    yolo = YOLO(str(MODEL_PATH))
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    dinov2.eval()
    transform = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    test_imgs = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    preloaded = []
    for p in test_imgs:
        bgr = cv2.imread(str(p))
        if bgr is not None:
            preloaded.append((p.name, bgr))

    # Warm-up 5 frames end-to-end
    for _, bgr in preloaded[:5]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        _ = yolo.predict(source=rgb, imgsz=512, conf=0.25, iou=0.50, device="cpu", verbose=False)
        pil = Image.fromarray(rgb)
        inp = transform(pil).unsqueeze(0)
        with torch.no_grad():
            _ = dinov2(inp)

    e2e_pii_ms = []
    det_only_ms = []
    redact_only_ms = []
    embed_only_ms = []

    for _, bgr in preloaded:
        frame = bgr.copy()
        t0 = time.perf_counter()

        # Stage 1: Sentinel detection
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = yolo.predict(source=rgb, imgsz=512, conf=0.25, iou=0.50, device="cpu", verbose=False)[0]
        t1 = time.perf_counter()

        pii_boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            for cid, conf, xyxy in zip(
                res.boxes.cls.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.xyxy.cpu().numpy(),
            ):
                if int(cid) in PII_CLASSES and float(conf) >= 0.25:
                    pii_boxes.append(xyxy)

        if not pii_boxes:
            continue

        # Stage 2: 2-stage PII redaction
        for box in pii_boxes:
            frame = sanitize_box_hybrid(frame, box)
        t2 = time.perf_counter()

        # Stage 3: DINOv2 ViT-S/14 embedding extraction
        sanitized_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = transform(Image.fromarray(sanitized_rgb)).unsqueeze(0)
        with torch.no_grad():
            vec = dinov2(inp)
            vec = torch.nn.functional.normalize(vec, dim=-1)
        t3 = time.perf_counter()

        det_only_ms.append((t1 - t0) * 1000.0)
        redact_only_ms.append((t2 - t1) * 1000.0)
        embed_only_ms.append((t3 - t2) * 1000.0)
        e2e_pii_ms.append((t3 - t0) * 1000.0)

    arr_e2e = np.array(e2e_pii_ms)
    e2e_stats = {
        "n_pii_frames": len(e2e_pii_ms),
        "e2e_mean_ms": round(float(arr_e2e.mean()), 2),
        "e2e_sd_ms": round(float(arr_e2e.std(ddof=1)), 2),
        "e2e_median_p50_ms": round(float(np.percentile(arr_e2e, 50)), 2),
        "e2e_iqr_ms": round(float(np.percentile(arr_e2e, 75) - np.percentile(arr_e2e, 25)), 2),
        "e2e_p95_ms": round(float(np.percentile(arr_e2e, 95)), 2),
        "stage_detector_mean_ms": round(float(np.mean(det_only_ms)), 2),
        "stage_redaction_mean_ms": round(float(np.mean(redact_only_ms)), 2),
        "stage_dinov2_mean_ms": round(float(np.mean(embed_only_ms)), 2),
    }
    print(json.dumps(e2e_stats, indent=2))

    OUT_PATH.write_text(json.dumps({"deduplication": dedup_stats, "e2e_fast_path": e2e_stats}, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
