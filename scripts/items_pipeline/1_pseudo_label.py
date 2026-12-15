import argparse
from pathlib import Path
from ultralytics import YOLOWorld

BASE_DIR = Path("/home/maks/Moderator-CNN")
CLASS_PROMPTS = {
    0: ["pistol", "handgun", "rifle", "firearm", "ammunition"],
    1: ["syringe", "hypodermic needle", "drug packet"],
    2: ["knife", "folding knife", "dagger", "machete", "brass knuckles"],
    3: ["license plate", "car number plate", "vehicle registration plate"],
    4: ["vin number plate", "serial number sticker", "barcode label", "imei label"],
    5: ["key blade", "metal key teeth", "house key", "car key blade"],
    6: ["passport", "id card", "driver license", "credit card", "bank card"],
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description="Offline pseudo-labeling via local YOLOv8s-Worldv2")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    weights = BASE_DIR / "yolov8s-worldv2.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Не найден локальный чекпоинт {weights}")

    flat_prompts, prompt_to_cls = [], {}
    for cls_id, prompts in CLASS_PROMPTS.items():
        for p in prompts:
            prompt_to_cls[len(flat_prompts)] = cls_id
            flat_prompts.append(p)

    model = YOLOWorld(str(weights))
    model.set_classes(flat_prompts)

    raw_imgs = BASE_DIR / "data/item_features/raw/images"
    raw_lbls = BASE_DIR / "data/item_features/raw/labels"
    raw_lbls.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in raw_imgs.iterdir() if p.suffix.lower() in IMG_EXTS)
    labeled, skipped = 0, 0
    for img_path in images:
        lbl_path = raw_lbls / f"{img_path.stem}.txt"
        if lbl_path.exists() and not args.overwrite:
            skipped += 1
            continue
        res = model.predict(str(img_path), conf=args.conf, verbose=False)[0]
        lines = []
        for box in res.boxes:
            cls_id = prompt_to_cls[int(box.cls[0])]
            cx, cy, w, h = box.xywhn[0].tolist()
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        labeled += 1

    print(f"✅ Pseudo-labeling завершен: обработано={labeled}, пропущено(уже размечены)={skipped}")


if __name__ == "__main__":
    main()
