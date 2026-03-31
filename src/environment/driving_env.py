"""
Simulated Driving Environment
==============================
A lightweight OpenAI-Gym-style environment that simulates a driving
scenario using synthetically generated DetectionResult objects.

During DDQN training the agent interacts with this environment.
State vectors are produced via the StateEncoder and reward is
computed by the RewardFunction.

This avoids needing a full simulator (CARLA/SUMO) while still providing
meaningful learning signal, consistent with the paper's simulation approach.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import cv2

from src.perception.yolov8_detector import DetectionResult, Detection
from src.perception.state_encoder import StateEncoder
from src.decision.reward_function import (
    RewardFunction, RewardInfo,
    ACTION_ACCELERATE, ACTION_DECELERATE,
    ACTION_LANE_CHANGE_LEFT, ACTION_LANE_CHANGE_RIGHT, ACTION_STOP,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fake detection generator (used during pure RL training without a camera)
# ─────────────────────────────────────────────────────────────────────────────

_ROAD_CLASS_POOL = [
    (2, "car"), (2, "car"), (2, "car"),
    (5, "bus"), (7, "truck"),
    (0, "person"), (0, "person"),
    (9, "traffic light"),
]


def _make_fake_detection(
    class_id: int,
    class_name: str,
    frame_w: int = 640,
    frame_h: int = 480,
) -> Detection:
    """Generate a random Detection with plausible bounding box."""
    cx = random.uniform(0.05, 0.95)
    cy = random.uniform(0.3, 0.95)
    bw = random.uniform(0.05, 0.25)
    bh = random.uniform(0.08, 0.30)
    x1n = max(0.0, cx - bw / 2)
    y1n = max(0.0, cy - bh / 2)
    x2n = min(1.0, cx + bw / 2)
    y2n = min(1.0, cy + bh / 2)
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=random.uniform(0.5, 0.99),
        bbox=(x1n * frame_w, y1n * frame_h, x2n * frame_w, y2n * frame_h),
        bbox_norm=(x1n, y1n, x2n, y2n),
    )


def _generate_scene(
    num_vehicles: int = 3,
    num_pedestrians: int = 1,
    has_traffic_light: bool = False,
    traffic_light_red: bool = False,
    frame_w: int = 640,
    frame_h: int = 480,
) -> DetectionResult:
    """Generate a synthetic DetectionResult for the RL environment."""
    detections = []
    blank = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    for _ in range(num_vehicles):
        cid, cname = random.choice([(2, "car"), (5, "bus"), (7, "truck")])
        detections.append(_make_fake_detection(cid, cname, frame_w, frame_h))

    for _ in range(num_pedestrians):
        detections.append(_make_fake_detection(0, "person", frame_w, frame_h))

    if has_traffic_light:
        tl = _make_fake_detection(9, "traffic light", frame_w, frame_h)
        # Paint a crude colored circle so color analysis works
        cx, cy = [int(v) for v in tl.center]
        color = (0, 0, 255) if traffic_light_red else (0, 255, 0)
        cv2.circle(blank, (cx, cy), 15, color, -1)
        detections.append(tl)

    return DetectionResult(
        frame=blank,
        detections=detections,
        inference_time_ms=1.0,
        frame_width=frame_w,
        frame_height=frame_h,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EgoState:
    speed: float = 0.5        # [0, 1] normalized
    lane: float = 0.0         # -1=left, 0=center, 1=right
    position: float = 0.0     # longitudinal progress [0, 1]
    collision: bool = False
    steps: int = 0


class DrivingEnvironment:
    """
    Lightweight simulated driving environment.

    Observation space : np.ndarray of shape (state_dim,)
    Action space      : Discrete(5)
      0 = Accelerate
      1 = Decelerate
      2 = Lane Change Left
      3 = Lane Change Right
      4 = Stop
    """

    OBSERVATION_SHAPE = (20,)

    def __init__(
        self,
        state_encoder: StateEncoder,
        reward_fn: RewardFunction,
        max_steps: int = 500,
        goal_distance: float = 1.0,
        difficulty: float = 0.5,   # 0=easy (fewer cars), 1=hard
    ):
        self.encoder      = state_encoder
        self.reward_fn    = reward_fn
        self.max_steps    = max_steps
        self.goal_dist    = goal_distance
        self.difficulty   = difficulty

        self._ego: EgoState = EgoState()
        self._scene: Optional[DetectionResult] = None
        self._state: np.ndarray = np.zeros(20, dtype=np.float32)

    # ── Gym-style interface ───────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Reset to a fresh episode and return initial state."""
        self._ego = EgoState()
        self.reward_fn.reset()
        self._refresh_scene()
        self.encoder.update_ego_state(self._ego.speed, self._ego.lane)
        self._state = self.encoder.encode(self._scene)
        return self._state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Apply action, advance simulation one step.

        Returns (next_state, reward, done, info)
        """
        assert 0 <= action < 5, f"Invalid action: {action}"
        prev_state = self._state.copy()

        # ── Apply action to ego vehicle ───────────────────────────────────────
        self._apply_action(action)
        self._ego.steps += 1

        # ── Stochastic scene refresh (new detections every few steps) ─────────
        if self._ego.steps % 5 == 0:
            self._refresh_scene()

        # ── Check collision (proximity + action) ──────────────────────────────
        nearest_dist = float(prev_state[2])
        if nearest_dist > 0.88 and action == ACTION_ACCELERATE:
            self._ego.collision = True

        # ── Update encoder with new ego state ─────────────────────────────────
        self.encoder.update_ego_state(self._ego.speed, self._ego.lane)
        self._state = self.encoder.encode(self._scene)

        # Inject collision flag into state
        if self._ego.collision:
            self._state[19] = 1.0

        # ── Compute reward ────────────────────────────────────────────────────
        goal_reached = self._ego.position >= self.goal_dist
        reward_info: RewardInfo = self.reward_fn.compute(
            state=prev_state,
            action=action,
            next_state=self._state,
            done=self._ego.collision,
            goal_reached=goal_reached,
        )

        # ── Done conditions ───────────────────────────────────────────────────
        done = (
            self._ego.collision
            or goal_reached
            or self._ego.steps >= self.max_steps
        )

        info = {
            "collision":    self._ego.collision,
            "goal_reached": goal_reached,
            "steps":        self._ego.steps,
            "ego_speed":    self._ego.speed,
            "ego_lane":     self._ego.lane,
            "progress":     self._ego.position,
            "reward_info":  str(reward_info),
        }

        return self._state.copy(), reward_info.total, done, info

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _apply_action(self, action: int) -> None:
        """Update ego vehicle state based on chosen action."""
        speed_step = 0.05
        lane_step  = 1.0

        if action == ACTION_ACCELERATE:
            self._ego.speed = min(1.0, self._ego.speed + speed_step)
            self._ego.position += self._ego.speed * 0.01
        elif action == ACTION_DECELERATE:
            self._ego.speed = max(0.0, self._ego.speed - speed_step)
            self._ego.position += self._ego.speed * 0.005
        elif action == ACTION_LANE_CHANGE_LEFT:
            self._ego.lane = max(-1.0, self._ego.lane - lane_step)
            self._ego.position += self._ego.speed * 0.008
        elif action == ACTION_LANE_CHANGE_RIGHT:
            self._ego.lane = min(1.0, self._ego.lane + lane_step)
            self._ego.position += self._ego.speed * 0.008
        elif action == ACTION_STOP:
            self._ego.speed = 0.0

    def _refresh_scene(self) -> None:
        """Generate a new synthetic scene based on difficulty."""
        d = self.difficulty
        num_vehicles    = random.randint(0, max(1, int(d * 8)))
        num_pedestrians = random.randint(0, max(0, int(d * 3)))
        has_tl  = random.random() < 0.3
        tl_red  = random.random() < 0.5 if has_tl else False
        self._scene = _generate_scene(
            num_vehicles=num_vehicles,
            num_pedestrians=num_pedestrians,
            has_traffic_light=has_tl,
            traffic_light_red=tl_red,
        )

    @property
    def action_names(self):
        return {0: "Accelerate", 1: "Decelerate", 2: "Lane Left",
                3: "Lane Right", 4: "Stop"}

    @staticmethod
    def from_config(cfg: dict, encoder: StateEncoder, reward_fn: RewardFunction) -> "DrivingEnvironment":
        env_cfg = cfg.get("environment", {})
        return DrivingEnvironment(
            state_encoder=encoder,
            reward_fn=reward_fn,
            max_steps=env_cfg.get("max_steps_per_episode", 500),
            goal_distance=1.0,
            difficulty=0.5,
        )
