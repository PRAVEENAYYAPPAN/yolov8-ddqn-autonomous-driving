"""
Run Full Integrated YOLOv8 + DDQN Pipeline
============================================
Loads trained models and runs the closed-loop perception-decision system
on a webcam, video file, or single image.

Usage
-----
    # Live webcam
    python scripts/run_pipeline.py --config configs/config.yaml

    # Video file
    python scripts/run_pipeline.py --config configs/config.yaml --video road_clip.mp4

    # Single image (prints action + saves annotated image)
    python scripts/run_pipeline.py --config configs/config.yaml --image frame.jpg

    # Benchmark (headless, print FPS and action statistics)
    python scripts/run_pipeline.py --config configs/config.yaml --video road_clip.mp4 --benchmark
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import cv2
import numpy as np

from src.pipeline import Pipeline
from src.decision.reward_function import ACTION_NAMES


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_benchmark(pipeline: Pipeline, video_path: str, max_frames: int = 300) -> None:
    """Run headless benchmark and report per-action statistics + FPS."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Error] Cannot open: {video_path}")
        return

    action_counts: Counter = Counter()
    inference_times = []
    frame_idx = 0

    print(f"\n[Benchmark] Processing up to {max_frames} frames from {video_path}...")
    t_total = time.perf_counter()

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        action, result = pipeline.run_single(frame)
        inference_times.append((time.perf_counter() - t0) * 1000)
        action_counts[ACTION_NAMES[action]] += 1
        frame_idx += 1

    cap.release()
    total_s = time.perf_counter() - t_total

    print(f"\n{'='*55}")
    print(f"  Benchmark Results ({frame_idx} frames)")
    print(f"{'='*55}")
    print(f"  Wall-clock time : {total_s:.2f}s")
    print(f"  FPS             : {frame_idx / total_s:.1f}")
    print(f"  Mean inf. time  : {np.mean(inference_times):.1f} ms/frame")
    print(f"  P95 inf. time   : {np.percentile(inference_times, 95):.1f} ms/frame")
    print(f"\n  Action Distribution:")
    for name, count in sorted(action_counts.items(), key=lambda x: -x[1]):
        pct = count / frame_idx * 100
        bar = "█" * int(pct / 2)
        print(f"    {name:<20} {count:>5} ({pct:4.1f}%)  {bar}")
    print(f"{'='*55}\n")


def run_single_image(pipeline: Pipeline, image_path: str) -> None:
    """Process one image, print the chosen action, save annotated result."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[Error] Cannot read image: {image_path}")
        return

    action, result = pipeline.run_single(frame)
    print(f"\n[Pipeline] Action: {action} — {ACTION_NAMES[action]}")
    print(f"           Detections: {len(result.detections)}")
    print(f"           Inference:  {result.inference_time_ms:.1f} ms")

    out_path = Path(image_path).stem + "_annotated.jpg"
    annotated = result.annotated_frame()
    cv2.imwrite(out_path, annotated)
    print(f"           Saved → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 + DDQN Pipeline")
    parser.add_argument("--config",    type=str, default="configs/config.yaml")
    parser.add_argument("--video",     type=str, default=None,
                        help="Path to video file (default: webcam)")
    parser.add_argument("--image",     type=str, default=None,
                        help="Path to single image file")
    parser.add_argument("--camera",    type=int, default=0,
                        help="Camera index for live feed")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run headless benchmark (requires --video)")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable visualization window")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.no_display:
        cfg["pipeline"]["display"] = False

    print(f"[run_pipeline]")
    print(f"  Config      : {args.config}")
    print(f"  YOLOv8 model: {cfg['paths'].get('best_yolo_model', 'auto')}")
    print(f"  DDQN model  : {cfg['paths'].get('best_ddqn_model', 'auto')}")

    pipeline = Pipeline.from_config(cfg)

    if args.image:
        run_single_image(pipeline, args.image)
    elif args.benchmark and args.video:
        run_benchmark(pipeline, args.video)
    elif args.video:
        pipeline.run_video(args.video)
    else:
        pipeline.run_camera(camera_index=args.camera)


if __name__ == "__main__":
    main()
