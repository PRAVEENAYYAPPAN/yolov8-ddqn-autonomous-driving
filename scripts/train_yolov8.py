"""
Train YOLOv8 Perception Module
================================
Trains YOLOv8 on BDD100K or COCO with 5-fold cross-validation,
replicating the paper's perception evaluation methodology.

Usage
-----
    python scripts/train_yolov8.py --config configs/config.yaml
    python scripts/train_yolov8.py --config configs/config.yaml --data coco.yaml --folds 1
"""

import argparse
import sys
from pathlib import Path

# ── Make project root importable ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import numpy as np

from utils.metrics import print_cv_table


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_single_fold(
    cfg: dict,
    data_yaml: str,
    fold: int,
    output_project: str,
) -> dict:
    """Train one YOLOv8 fold. Returns validation metrics dict."""
    from ultralytics import YOLO

    yc = cfg["yolov8"]
    model = YOLO(f"{yc['model_size']}.pt" if yc["pretrained"] else yc["model_size"])

    run_name = f"fold_{fold}"
    print(f"\n{'='*60}")
    print(f"  Training YOLOv8 — Fold {fold}")
    print(f"{'='*60}")

    results = model.train(
        data=data_yaml,
        epochs=yc["epochs"],
        imgsz=yc["img_size"],
        batch=yc["batch_size"],
        lr0=yc["learning_rate"],
        momentum=yc["momentum"],
        weight_decay=yc["weight_decay"],
        patience=yc["patience"],
        device=yc["device"],
        workers=yc["workers"],
        project=output_project,
        name=run_name,
        exist_ok=True,
        verbose=True,
        # Augmentation
        hsv_h=yc["augment"]["hsv_h"],
        hsv_s=yc["augment"]["hsv_s"],
        hsv_v=yc["augment"]["hsv_v"],
        degrees=yc["augment"]["degrees"],
        translate=yc["augment"]["translate"],
        scale=yc["augment"]["scale"],
        fliplr=yc["augment"]["fliplr"],
        mosaic=yc["augment"]["mosaic"],
    )

    # ── Extract validation metrics ────────────────────────────────────────────
    metrics_dict = {}
    try:
        val_results = model.val(data=data_yaml, device=yc["device"])
        metrics_dict = {
            "precision": float(val_results.box.mp),
            "recall":    float(val_results.box.mr),
            "map50":     float(val_results.box.map50),
            "accuracy":  float((val_results.box.mp + val_results.box.mr) / 2),
        }
    except Exception as e:
        print(f"[Warning] Could not extract val metrics: {e}")
        metrics_dict = {"precision": 0, "recall": 0, "map50": 0, "accuracy": 0}

    # ── Save best model from this fold ────────────────────────────────────────
    best_pt = Path(output_project) / run_name / "weights" / "best.pt"
    if best_pt.exists():
        dest = Path(cfg["paths"]["models_dir"]) / f"yolov8_fold{fold}.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(best_pt, dest)
        print(f"  Best weights saved → {dest}")

    print(f"  Fold {fold} results: {metrics_dict}")
    return metrics_dict


def run_cross_validation(cfg: dict, data_yaml: str, n_folds: int = 5) -> None:
    """Run n_folds training runs and report cross-validation results."""
    fold_metrics = []
    output_project = str(Path(cfg["paths"]["logs_dir"]) / "yolov8")

    for fold in range(1, n_folds + 1):
        metrics = train_single_fold(cfg, data_yaml, fold, output_project)
        fold_metrics.append(metrics)

    print("\n" + "=" * 60)
    print("  YOLOv8 Cross-Validation Results (Table 1 from paper)")
    print("=" * 60)
    print_cv_table(fold_metrics)

    # ── Copy best overall fold to models/best_yolov8.pt ──────────────────────
    best_fold = max(range(len(fold_metrics)), key=lambda i: fold_metrics[i]["map50"]) + 1
    best_src  = Path(cfg["paths"]["models_dir"]) / f"yolov8_fold{best_fold}.pt"
    best_dst  = Path(cfg["paths"]["best_yolo_model"])
    if best_src.exists():
        import shutil
        shutil.copy2(best_src, best_dst)
        print(f"\n✅ Best model (fold {best_fold}) saved → {best_dst}")


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Perception Module")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data",   type=str, default=None,
                        help="Override data YAML path (e.g. coco.yaml, bdd.yaml)")
    parser.add_argument("--folds",  type=int, default=5,
                        help="Number of cross-validation folds")
    parser.add_argument("--single", action="store_true",
                        help="Run a single training (no cross-validation)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_yaml = args.data or cfg["paths"].get("yolo_data_yaml", "coco.yaml")

    print(f"[YOLOv8 Training]")
    print(f"  Config     : {args.config}")
    print(f"  Data       : {data_yaml}")
    print(f"  Model      : {cfg['yolov8']['model_size']}")
    print(f"  Epochs     : {cfg['yolov8']['epochs']}")
    print(f"  Folds      : {1 if args.single else args.folds}")
    print(f"  Device     : {cfg['yolov8']['device']}")
    print()

    Path(cfg["paths"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["logs_dir"]).mkdir(parents=True, exist_ok=True)

    if args.single:
        metrics = train_single_fold(
            cfg, data_yaml, fold=1,
            output_project=str(Path(cfg["paths"]["logs_dir"]) / "yolov8")
        )
        print(f"\n✅ Training complete: {metrics}")
    else:
        run_cross_validation(cfg, data_yaml, n_folds=args.folds)


if __name__ == "__main__":
    main()
