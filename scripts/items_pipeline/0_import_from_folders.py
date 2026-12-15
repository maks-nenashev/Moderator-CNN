import argparse
from pathlib import Path
import shutil
from ultralytics import YOLOWorld

BASE_DIR = Path("/home/maks/Moderator-CNN")
INBOX_DIR = BASE_DIR / "data/item_features/inbox"
RAW_IMGS = BASE_DIR / "data/item_features/raw/images"
RAW_LBLS = BASE_DIR / "data/item_features/raw/labels"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

FOLDER_MAP = {
    "0_firearm_ammo":     (0, ["pistol", "handgun", "rifle", "firearm", "ammunition"]),
    "1_narcotics_risk":   (1, ["syringe", "hypodermic needle", "drug packet"]),
    "2_blade_weapon":     (2, ["knife", "folding knife", "dagger", "machete"]),
    "3_license_plate":    (3, ["license plate", "car number plate"]),
    "4_vin_frame_serial": (4, ["serial number sticker", "barcode label", "vin plate"]),
    "5_key_biting":       (5, ["metal key", "house key", "car key"]),
    "6_document_pii":     (6, ["passport", "id card", "driver license", "credit card"]),
}


def parse_yolo_line_to_bbox(line: str, target_cls: int) -> str | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    coords = [float(x) for x in parts[1:]]
    if len(parts) == 5:
        cx, cy, w, h = coords
    else:
        xs = coords[0::2]
        ys = coords[1::2]
        if not xs or not ys or len(xs) != len(ys):
            return None
        min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
        min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
        w, h = max_x - min_x, max_y - min_y
        if w <= 1e-4 or h <= 1e-4:
            return None
        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    return f"{target_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    ap = argparse.ArgumentParser(description="Import images/labels from class folders into raw/")
    ap.add_argument("--auto-label", action="store_true")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    RAW_IMGS.mkdir(parents=True, exist_ok=True)
    RAW_LBLS.mkdir(parents=True, exist_ok=True)

    world_model = None
    if args.auto_label:
        weights = BASE_DIR / "yolov8s-worldv2.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Не найден локальный {weights}")
        world_model = YOLOWorld(str(weights))

    imported, remapped, poly_converted, autolabeled = 0, 0, 0, 0
    for folder_name, (target_cls, prompts) in FOLDER_MAP.items():
        src_dir = INBOX_DIR / folder_name
        if not src_dir.is_dir():
            continue

        imgs = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not imgs:
            continue

        if world_model is not None:
            world_model.set_classes(prompts)

        for idx, img_p in enumerate(imgs):
            out_stem = f"{folder_name}_{idx:05d}_{img_p.stem}"
            dst_img = RAW_IMGS / f"{out_stem}{img_p.suffix.lower()}"
            dst_lbl = RAW_LBLS / f"{out_stem}.txt"
            shutil.copy2(img_p, dst_img)
            imported += 1

            cand_lbls = [
                img_p.with_suffix(".txt"),
                img_p.parent.parent / "labels" / f"{img_p.stem}.txt",
            ]
            src_lbl = next((c for c in cand_lbls if c.is_file()), None)

            if src_lbl is not None:
                new_lines = []
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    raw_parts = line.strip().split()
                    converted = parse_yolo_line_to_bbox(line, target_cls)
                    if converted is not None:
                        if len(raw_parts) > 5:
                            poly_converted += 1
                        new_lines.append(converted)
                dst_lbl.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
                remapped += 1
            elif world_model is not None:
                res = world_model.predict(str(dst_img), conf=args.conf, verbose=False)[0]
                lines = []
                for box in res.boxes:
                    cx, cy, w, h = box.xywhn[0].tolist()
                    lines.append(f"{target_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                autolabeled += 1

    print(f"✅ Импорт завершён: фото={imported}, разметки={remapped}, полигонов_в_bbox={poly_converted}, авторазмечено={autolabeled}")


if __name__ == "__main__":
    main()
