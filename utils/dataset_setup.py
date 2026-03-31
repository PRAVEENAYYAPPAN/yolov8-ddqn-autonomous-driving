"""
Dataset Setup Utility
======================
Prepares BDD100K or COCO data into YOLOv8-compatible format.

BDD100K: Manual download required (see instructions below).
         Script handles annotation conversion → YOLO format.

COCO:    Auto-downloaded via fiftyone or direct URL.

Usage
-----
    python utils/dataset_setup.py --dataset bdd100k --data_dir ./data/bdd100k
    python utils/dataset_setup.py --dataset coco    --data_dir ./data/coco
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


# ── Road-relevant class mappings ──────────────────────────────────────────────

BDD100K_CLASSES = {
    "car": 0,
    "truck": 1,
    "bus": 2,
    "person": 3,
    "traffic light": 4,
    "traffic sign": 5,
    "motorcycle": 6,
    "bicycle": 7,
}

COCO_TO_YOLO = {
    # COCO_id : (yolo_id, name)
    2:  (0, "car"),
    7:  (1, "truck"),
    6:  (2, "bus"),
    1:  (3, "person"),
    10: (4, "traffic light"),
    3:  (5, "motorcycle"),
    2:  (0, "car"),
    4:  (6, "bicycle"),
}


# ─────────────────────────────────────────────────────────────────────────────
# BDD100K
# ─────────────────────────────────────────────────────────────────────────────

def convert_bdd100k_to_yolo(bdd_dir: Path, output_dir: Path) -> None:
    """
    Convert BDD100K detection annotations (JSON) to YOLO .txt format.

    BDD100K directory structure expected:
        bdd_dir/
          images/
            train/  *.jpg
            val/    *.jpg
          labels/
            det_20/
              det_train.json
              det_val.json
    """
    print("[BDD100K] Converting annotations to YOLO format...")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    for split in ["train", "val"]:
        json_path = bdd_dir / "labels" / "det_20" / f"det_{split}.json"
        if not json_path.exists():
            print(f"  [!] Annotation file not found: {json_path}")
            continue

        with open(json_path) as f:
            annotations = json.load(f)

        converted = 0
        for item in annotations:
            img_name = item["name"]
            src_img  = bdd_dir / "images" / split / img_name
            dst_img  = output_dir / "images" / split / img_name
            dst_lbl  = output_dir / "labels" / split / (Path(img_name).stem + ".txt")

            # Copy image
            if src_img.exists():
                shutil.copy2(src_img, dst_img)

            # Convert bounding boxes
            labels = item.get("labels", [])
            if not labels:
                continue

            lines = []
            for lbl in labels:
                cat = lbl.get("category", "")
                if cat not in BDD100K_CLASSES:
                    continue
                cls_id = BDD100K_CLASSES[cat]
                box2d  = lbl.get("box2d", {})
                if not box2d:
                    continue
                x1, y1 = box2d["x1"], box2d["y1"]
                x2, y2 = box2d["x2"], box2d["y2"]

                # YOLO format: class cx cy w h (all normalized)
                # BDD100K images are 1280×720
                iw, ih = 1280.0, 720.0
                cx = ((x1 + x2) / 2) / iw
                cy = ((y1 + y2) / 2) / ih
                w  = (x2 - x1) / iw
                h  = (y2 - y1) / ih
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            with open(dst_lbl, "w") as f:
                f.write("\n".join(lines))
            converted += 1

        print(f"  [{split}] Converted {converted} images.")

    # Write dataset.yaml
    yaml_path = output_dir / "dataset.yaml"
    nc = len(BDD100K_CLASSES)
    names = [k for k, _ in sorted(BDD100K_CLASSES.items(), key=lambda x: x[1])]
    with open(yaml_path, "w") as f:
        f.write(f"path: {output_dir.resolve()}\n")
        f.write(f"train: images/train\n")
        f.write(f"val:   images/val\n")
        f.write(f"nc: {nc}\n")
        f.write(f"names: {names}\n")
    print(f"[BDD100K] dataset.yaml written → {yaml_path}")


# ─────────────────────────────────────────────────────────────────────────────
# COCO (road-relevant subset)
# ─────────────────────────────────────────────────────────────────────────────

def setup_coco(output_dir: Path) -> None:
    """
    Download COCO 2017 val subset and convert to YOLO format using fiftyone.
    Filters only road-relevant classes.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        print("[COCO] fiftyone not found. Install with: pip install fiftyone")
        print("       Then re-run this script.")
        _print_manual_coco_instructions(output_dir)
        return

    classes = list(COCO_TO_YOLO.values())
    class_names = [c[1] for c in classes]

    print(f"[COCO] Downloading COCO 2017 (classes: {class_names})...")
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        splits=["train", "validation"],
        label_types=["detections"],
        classes=class_names,
        max_samples=11240,   # Match paper's dataset size
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[COCO] Exporting to YOLO format → {output_dir}")
    dataset.export(
        export_dir=str(output_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        classes=class_names,
    )
    print("[COCO] Export complete.")


def _print_manual_coco_instructions(output_dir: Path) -> None:
    print("""
─────────────────────────────────────────────────────────
Manual COCO Setup Instructions
─────────────────────────────────────────────────────────
1. Download COCO 2017:
   wget http://images.cocodataset.org/zips/train2017.zip
   wget http://images.cocodataset.org/zips/val2017.zip
   wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

2. Extract:
   unzip train2017.zip -d data/coco/images/
   unzip val2017.zip   -d data/coco/images/
   unzip annotations_trainval2017.zip -d data/coco/

3. Use Ultralytics built-in COCO yaml:
   data: coco.yaml   (auto-downloaded during training)

OR — easiest option: run training with:
   yolo detect train data=coco.yaml model=yolov8m.pt epochs=100

Ultralytics will handle the download automatically.
─────────────────────────────────────────────────────────
""")


# ─────────────────────────────────────────────────────────────────────────────
# BDD100K download instructions
# ─────────────────────────────────────────────────────────────────────────────

def print_bdd100k_instructions() -> None:
    print("""
─────────────────────────────────────────────────────────
BDD100K Download Instructions (Manual — requires account)
─────────────────────────────────────────────────────────
1. Register at: https://bdd-data.berkeley.edu/

2. Download these files:
   • bdd100k_images_det.zip   (~1.8GB)
   • bdd100k_labels_release.zip

3. Extract into: ./data/bdd100k/
   Expected structure:
     data/bdd100k/
       images/
         train/  (70,000 images)
         val/    (10,000 images)
       labels/
         det_20/
           det_train.json
           det_val.json

4. Then run:
   python utils/dataset_setup.py --dataset bdd100k --data_dir ./data/bdd100k

─────────────────────────────────────────────────────────
Alternatively, use the Ultralytics auto-download with:
   data: bdd.yaml   (if available in your ultralytics version)
─────────────────────────────────────────────────────────
""")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Dataset Setup for YOLOv8+DDQN Project")
    parser.add_argument("--dataset",  choices=["bdd100k", "coco"], required=True)
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to raw dataset (BDD100K) or output dir (COCO)")
    parser.add_argument("--output_dir", type=str, default="./data/yolo_ready",
                        help="Where to write YOLO-format dataset")
    args = parser.parse_args()

    if args.dataset == "bdd100k":
        bdd_dir = Path(args.data_dir)
        if not bdd_dir.exists():
            print_bdd100k_instructions()
            return
        out_dir = Path(args.output_dir) / "bdd100k_yolo"
        convert_bdd100k_to_yolo(bdd_dir, out_dir)
        print(f"\n✅ BDD100K YOLO dataset ready at: {out_dir}")
        print(f"   Use in training: --data {out_dir}/dataset.yaml")

    elif args.dataset == "coco":
        out_dir = Path(args.output_dir) / "coco_yolo"
        setup_coco(out_dir)
        print(f"\n✅ COCO YOLO dataset ready at: {out_dir}")


if __name__ == "__main__":
    main()
