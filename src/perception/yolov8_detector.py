"""
YOLOv8 Perception Module
========================
Wraps the Ultralytics YOLOv8 model for real-time road object detection.
Outputs structured DetectionResult objects for downstream DDQN state encoding.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch


@dataclass
class Detection:
    """Single detected object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2 (pixel coords)
    bbox_norm: Tuple[float, float, float, float]  # normalized 0-1

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def center_norm(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_norm
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area_norm(self) -> float:
        x1, y1, x2, y2 = self.bbox_norm
        return (x2 - x1) * (y2 - y1)

    @property
    def estimated_distance(self) -> float:
        """
        Rough distance proxy: larger bounding box → closer object.
        Returns a normalized value where 1.0 = very close, 0.0 = far away.
        """
        return float(np.clip(self.area_norm * 10, 0.0, 1.0))


@dataclass
class DetectionResult:
    """Full output of one YOLOv8 forward pass."""
    frame: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    frame_width: int = 640
    frame_height: int = 640

    # ── Convenience filters ───────────────────────────────────────────────────
    def by_class(self, *class_names: str) -> List[Detection]:
        return [d for d in self.detections if d.class_name in class_names]

    def vehicles(self) -> List[Detection]:
        return self.by_class("car", "truck", "bus", "motorcycle")

    def pedestrians(self) -> List[Detection]:
        return self.by_class("person")

    def traffic_lights(self) -> List[Detection]:
        return self.by_class("traffic light")

    def traffic_signs(self) -> List[Detection]:
        return self.by_class("traffic sign", "stop sign")

    def obstacles(self) -> List[Detection]:
        """Everything that could impede driving."""
        return self.vehicles() + self.pedestrians()

    def nearest_obstacle(self) -> Optional[Detection]:
        obs = self.obstacles()
        if not obs:
            return None
        return max(obs, key=lambda d: d.estimated_distance)

    def annotated_frame(self) -> np.ndarray:
        """Return frame with bounding boxes drawn."""
        img = self.frame.copy()
        COLOR_MAP = {
            "car": (0, 255, 0),
            "truck": (0, 200, 100),
            "bus": (0, 180, 200),
            "person": (255, 100, 0),
            "traffic light": (255, 255, 0),
            "traffic sign": (200, 0, 255),
            "motorcycle": (100, 255, 100),
            "bicycle": (50, 200, 255),
        }
        for det in self.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = COLOR_MAP.get(det.class_name, (200, 200, 200))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"FPS: {1000/max(self.inference_time_ms,1):.1f} | Objects: {len(self.detections)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return img


class YOLOv8Detector:
    """
    Real-time road object detector using YOLOv8.

    Usage
    -----
    detector = YOLOv8Detector(model_path="yolov8m.pt", conf=0.25)
    result = detector.detect(frame)          # np.ndarray BGR image
    annotated = result.annotated_frame()
    """

    # Road-relevant COCO class names (index → name)
    ROAD_CLASSES = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
        9: "traffic light",
        11: "stop sign",
    }

    def __init__(
        self,
        model_path: str = "yolov8m.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cuda",
        classes: Optional[List[int]] = None,
        img_size: int = 640,
    ):
        """
        Parameters
        ----------
        model_path : Path to .pt weights file, or Ultralytics model name
                     (e.g. "yolov8m.pt" downloads pretrained COCO weights).
        conf       : Confidence threshold for detection.
        iou        : IoU threshold for NMS.
        device     : "cuda" or "cpu".
        classes    : List of COCO class IDs to keep. None = all road classes.
        img_size   : Inference image size.
        """
        from ultralytics import YOLO

        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"[YOLOv8Detector] Loading model: {model_path} on {self.device}")

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.img_size = img_size
        self.classes = classes or list(self.ROAD_CLASSES.keys())

        # Warm-up run
        dummy = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        self.model(dummy, verbose=False, device=self.device)
        print("[YOLOv8Detector] Warm-up complete. Ready for inference.")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Run YOLOv8 on a single BGR frame.

        Returns DetectionResult with all road-relevant detections.
        """
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.img_size,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000

        detections: List[Detection] = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls.item())
                cls_name = self.ROAD_CLASSES.get(cls_id, r.names.get(cls_id, str(cls_id)))
                conf_val = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox_norm = (x1 / w, y1 / h, x2 / w, y2 / h)
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf_val,
                    bbox=(x1, y1, x2, y2),
                    bbox_norm=bbox_norm,
                ))

        return DetectionResult(
            frame=frame,
            detections=detections,
            inference_time_ms=inference_ms,
            frame_width=w,
            frame_height=h,
        )

    def detect_batch(self, frames: List[np.ndarray]) -> List[DetectionResult]:
        """Run detection on a batch of frames."""
        return [self.detect(f) for f in frames]

    @staticmethod
    def from_config(cfg: dict) -> "YOLOv8Detector":
        yc = cfg["yolov8"]
        return YOLOv8Detector(
            model_path=cfg["paths"].get("best_yolo_model", f"{yc['model_size']}.pt"),
            conf=yc["conf_threshold"],
            iou=yc["iou_threshold"],
            device=yc["device"],
            img_size=yc["img_size"],
        )
