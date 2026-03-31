"""
State Encoder
=============
Converts raw YOLOv8 DetectionResult objects into fixed-size numerical
state vectors that the DDQN agent can consume.

State vector (20-dimensional):
  [0]   normalized x-center of nearest obstacle
  [1]   normalized y-center of nearest obstacle
  [2]   estimated distance to nearest obstacle (1=close, 0=far)
  [3]   number of vehicles in left lane zone   (normalized 0-1)
  [4]   number of vehicles in center lane zone (normalized 0-1)
  [5]   number of vehicles in right lane zone  (normalized 0-1)
  [6]   number of pedestrians visible          (normalized 0-1)
  [7]   traffic light detected (0/1)
  [8]   traffic light state: red=1, green=-1, unknown=0
  [9]   nearest vehicle x-center (norm)
  [10]  nearest vehicle y-center (norm)
  [11]  nearest vehicle distance
  [12]  total obstacle count (normalized, max=10)
  [13]  ego lane zone occupation flag (1=occupied)
  [14]  left zone occupation flag
  [15]  right zone occupation flag
  [16]  stop sign detected (0/1)
  [17]  current simulated speed (normalized 0-1)
  [18]  current simulated lane position (-1=left, 0=center, 1=right)
  [19]  collision imminent flag (1 if nearest obstacle dist > 0.7)
"""

from __future__ import annotations
from typing import Optional
import numpy as np

from src.perception.yolov8_detector import DetectionResult, Detection


# Traffic light hue ranges in HSV (very rough)
_RED_LOWER1 = (0, 120, 70)
_RED_UPPER1 = (10, 255, 255)
_RED_LOWER2 = (170, 120, 70)
_RED_UPPER2 = (180, 255, 255)
_GREEN_LOWER = (40, 50, 50)
_GREEN_UPPER = (90, 255, 255)


def _classify_traffic_light_color(frame: np.ndarray, det: Detection) -> int:
    """
    Returns +1 for red, -1 for green, 0 for unknown/yellow.
    Uses HSV color analysis of the bounding box ROI.
    """
    import cv2
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in det.bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    import numpy as np
    red1 = cv2.inRange(hsv, np.array(_RED_LOWER1), np.array(_RED_UPPER1))
    red2 = cv2.inRange(hsv, np.array(_RED_LOWER2), np.array(_RED_UPPER2))
    green = cv2.inRange(hsv, np.array(_GREEN_LOWER), np.array(_GREEN_UPPER))
    red_px = cv2.countNonZero(red1) + cv2.countNonZero(red2)
    green_px = cv2.countNonZero(green)
    if red_px > green_px and red_px > 5:
        return 1    # red
    if green_px > red_px and green_px > 5:
        return -1   # green
    return 0        # unknown / yellow


class StateEncoder:
    """
    Converts a DetectionResult → fixed-size numpy state vector for DDQN.

    Parameters
    ----------
    state_dim       : Dimensionality of the output vector (must be ≥ 20).
    lane_thresholds : Tuple (left_boundary, right_boundary) in normalized x,
                      defining where center lane starts/ends.
    max_obstacles   : Normalization cap for obstacle count.
    """

    STATE_DIM = 20

    def __init__(
        self,
        lane_thresholds: tuple = (0.33, 0.66),
        max_obstacles: int = 10,
        enable_color_analysis: bool = True,
    ):
        self.left_boundary, self.right_boundary = lane_thresholds
        self.max_obstacles = max_obstacles
        self.enable_color = enable_color_analysis

        # Simulated ego state (updated externally by the environment)
        self._ego_speed: float = 0.5
        self._ego_lane: float = 0.0   # -1=left, 0=center, 1=right

    def update_ego_state(self, speed: float, lane: float):
        """Called by the driving environment to keep ego state current."""
        self._ego_speed = float(np.clip(speed, 0.0, 1.0))
        self._ego_lane = float(np.clip(lane, -1.0, 1.0))

    def _lane_zone(self, cx_norm: float) -> str:
        if cx_norm < self.left_boundary:
            return "left"
        elif cx_norm < self.right_boundary:
            return "center"
        else:
            return "right"

    def encode(self, result: DetectionResult) -> np.ndarray:
        """
        Encode detections into a STATE_DIM-dimensional float32 state vector.
        """
        state = np.zeros(self.STATE_DIM, dtype=np.float32)

        obstacles = result.obstacles()
        vehicles = result.vehicles()
        pedestrians = result.pedestrians()
        traffic_lights = result.traffic_lights()
        stop_signs = result.by_class("stop sign")

        # ── Nearest obstacle ─────────────────────────────────────────────────
        nearest = result.nearest_obstacle()
        if nearest:
            cx, cy = nearest.center_norm
            state[0] = cx
            state[1] = cy
            state[2] = nearest.estimated_distance
        else:
            state[0] = 0.5   # assume center
            state[1] = 0.0   # no obstacle
            state[2] = 0.0

        # ── Lane occupation counts ───────────────────────────────────────────
        left_count = center_count = right_count = 0
        for v in vehicles:
            zone = self._lane_zone(v.center_norm[0])
            if zone == "left":
                left_count += 1
            elif zone == "center":
                center_count += 1
            else:
                right_count += 1

        state[3] = min(left_count, self.max_obstacles) / self.max_obstacles
        state[4] = min(center_count, self.max_obstacles) / self.max_obstacles
        state[5] = min(right_count, self.max_obstacles) / self.max_obstacles

        # ── Pedestrian count ─────────────────────────────────────────────────
        state[6] = min(len(pedestrians), self.max_obstacles) / self.max_obstacles

        # ── Traffic light ─────────────────────────────────────────────────────
        if traffic_lights:
            state[7] = 1.0
            tl = traffic_lights[0]
            if self.enable_color:
                color = _classify_traffic_light_color(result.frame, tl)
            else:
                color = 0
            state[8] = float(color)  # 1=red, -1=green, 0=unknown
        else:
            state[7] = 0.0
            state[8] = 0.0

        # ── Nearest vehicle ──────────────────────────────────────────────────
        if vehicles:
            nearest_veh = max(vehicles, key=lambda d: d.estimated_distance)
            vx, vy = nearest_veh.center_norm
            state[9]  = vx
            state[10] = vy
            state[11] = nearest_veh.estimated_distance
        else:
            state[9] = state[10] = state[11] = 0.0

        # ── Total obstacle count ─────────────────────────────────────────────
        state[12] = min(len(obstacles), self.max_obstacles) / self.max_obstacles

        # ── Ego lane zone occupation ─────────────────────────────────────────
        ego_cx_norm = (self._ego_lane + 1) / 2   # map [-1,1] → [0,1]
        ego_zone = self._lane_zone(ego_cx_norm)
        state[13] = 1.0 if ego_zone == "center" else 0.0
        state[14] = 1.0 if left_count > 0 else 0.0
        state[15] = 1.0 if right_count > 0 else 0.0

        # ── Stop sign ────────────────────────────────────────────────────────
        state[16] = 1.0 if stop_signs else 0.0

        # ── Ego state ────────────────────────────────────────────────────────
        state[17] = self._ego_speed
        state[18] = (self._ego_lane + 1) / 2   # normalize to [0,1]

        # ── Collision imminent ────────────────────────────────────────────────
        state[19] = 1.0 if (nearest and nearest.estimated_distance > 0.7) else 0.0

        return state

    def encode_batch(self, results: list) -> np.ndarray:
        """Encode a list of DetectionResults → (N, STATE_DIM) array."""
        return np.stack([self.encode(r) for r in results], axis=0)

    @staticmethod
    def from_config(cfg: dict) -> "StateEncoder":
        env_cfg = cfg.get("environment", {})
        lane_w = env_cfg.get("lane_width", 0.33)
        return StateEncoder(
            lane_thresholds=(lane_w, 1.0 - lane_w),
            max_obstacles=10,
        )
