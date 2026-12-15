import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
from PIL import Image

BASE_DIR = Path("/home/maks/Moderator-CNN")
FEAT_DIR = BASE_DIR / "data/item_features"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NUM_CLASSES = 7


def validate_pair(img_path: Path, lbl_path: Path):
    try:
        with Image.open(img_path) as im:
            im.verify()
    except Exception:
        return None

    boxes = []
    if lbl_path.is_file():
        for raw in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                return None
            cls_id = int(parts[0])
            if not (0 <= cls_id < NUM_CLASSES):
                return None
            cx, cy, w, h = map(float, parts[1:])
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
            if w <= 1e-4 or h <= 1e-4:
                continue
            boxes.append((cls_id, cx, cy, w, h))
    return boxes


def split_items(items: list, rng: random.Random):
    rng.shuffle(items)
    n = len(items)
    if n == 0:
        return [], [], []
    if n < 3:
        return items, [], []
    n_test = max(1, round(n * 0.05))
    n_val = max(1, round(n * 0.15))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    return items[n_test + n_val :], items[:n_val], items[n_val : n_val + n_test]


def main():
    ap = argparse.ArgumentParser(description="Validate and split ITMS Sentinel dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-neg-ratio", type=float, default=0.25)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    raw_imgs = FEAT_DIR / "raw/images"
    raw_lbls = FEAT_DIR / "raw/labels"
    neg_dir = FEAT_DIR / "hard_negatives"

    buckets = defaultdict(list)
    invalid_count = 0
    for img_p in sorted(p for p in raw_imgs.iterdir() if p.suffix.lower() in IMG_EXTS):
        lbl_p = raw_lbls / f"{img_p.stem}.txt"
        boxes = validate_pair(img_p, lbl_p)
        if boxes is None:
            invalid_count += 1
            continue
        dom_cls = Counter(b[0] for b in boxes).most_common(1)[0][0] if boxes else -1
        buckets[dom_cls].append((img_p, boxes))

    splits = {"train": [], "val": [], "test": []}
    for cls_id in sorted(buckets.keys()):
        tr, va, te = split_items(buckets[cls_id], rng)
        splits["train"].extend(tr)
        splits["val"].extend(va)
        splits["test"].extend(te)

    # Hard negatives (фоновые кадры без объектов)
    neg_imgs = [p for p in sorted(neg_dir.iterdir()) if p.suffix.lower() in IMG_EXTS and validate_pair(p, Path("/nonexistent")) is not None]
    pos_total = sum(len(v) for v in splits.values())
    max_negs = int(pos_total * args.max_neg_ratio) if pos_total > 0 else len(neg_imgs)
    rng.shuffle(neg_imgs)
    neg_pairs = [(p, []) for p in neg_imgs[:max_negs]]
    ntr, nva, nte = split_items(neg_pairs, rng)
    splits["train"].extend(ntr)
    splits["val"].extend(nva)
    splits["test"].extend(nte)

    class_counts = {s: Counter() for s in splits}
    for split_name, records in splits.items():
        img_out = FEAT_DIR / split_name / "images"
        lbl_out = FEAT_DIR / split_name / "labels"
        shutil.rmtree(img_out, ignore_errors=True)
        shutil.rmtree(lbl_out, ignore_errors=True)
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx, (src_img, boxes) in enumerate(records):
            dst_stem = f"{split_name}_{idx:05d}_{src_img.stem}"
            shutil.copy2(src_img, img_out / f"{dst_stem}{src_img.suffix.lower()}")
            lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
            (lbl_out / f"{dst_stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            for b in boxes:
                class_counts[split_name][b[0]] += 1

    manifest = {
        "seed": args.seed,
        "invalid_skipped": invalid_count,
        "splits": {k: len(v) for k, v in splits.items()},
        "boxes_per_class": {k: dict(v) for k, v in class_counts.items()},
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest["sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    (FEAT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"✅ Датасет собран | splits={manifest['splits']} | invalid={invalid_count} | sha256={manifest['sha256'][:12]}")


if __name__ == "__main__":
    main()
