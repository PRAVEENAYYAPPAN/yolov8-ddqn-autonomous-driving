"""
Reward Function
===============
Computes scalar rewards for each driving action taken by the DDQN agent.
Encodes the paper's reward strategy:
  - Positive: safe distance kept, lane keeping, forward progress, stopping at red
  - Negative: collision, red-light violation, sudden maneuvers, unsafe following
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np


# Action constants (must match environment action space)
ACTION_ACCELERATE       = 0
ACTION_DECELERATE       = 1
ACTION_LANE_CHANGE_LEFT = 2
ACTION_LANE_CHANGE_RIGHT = 3
ACTION_STOP             = 4

ACTION_NAMES = {
    ACTION_ACCELERATE:        "Accelerate",
    ACTION_DECELERATE:        "Decelerate",
    ACTION_LANE_CHANGE_LEFT:  "Lane Change Left",
    ACTION_LANE_CHANGE_RIGHT: "Lane Change Right",
    ACTION_STOP:              "Stop",
}


@dataclass
class RewardInfo:
    """Detailed breakdown of each reward component."""
    total: float = 0.0
    collision: float = 0.0
    safe_distance: float = 0.0
    lane_keeping: float = 0.0
    forward_progress: float = 0.0
    smooth_action: float = 0.0
    traffic_light: float = 0.0
    goal: float = 0.0

    def __str__(self) -> str:
        parts = []
        for k, v in self.__dict__.items():
            if k != "total" and abs(v) > 0.01:
                parts.append(f"{k}={v:+.1f}")
        return f"R={self.total:+.1f} ({', '.join(parts)})"


class RewardFunction:
    """
    Computes per-step reward given the current state vector and action taken.

    The state vector layout is defined in state_encoder.py:
      state[2]  = nearest obstacle estimated distance (1=close, 0=far)
      state[7]  = traffic light detected
      state[8]  = traffic light color (1=red, -1=green)
      state[17] = ego speed
      state[19] = collision imminent flag
    """

    def __init__(self, reward_cfg: Optional[dict] = None):
        cfg = reward_cfg or {}
        self.R_COLLISION          = cfg.get("collision",            -100.0)
        self.R_SAFE_DIST_VIOL     = cfg.get("safe_distance_violation", -10.0)
        self.R_LANE_KEEPING       = cfg.get("lane_keeping",            +2.0)
        self.R_FORWARD_PROGRESS   = cfg.get("forward_progress",        +5.0)
        self.R_SMOOTH              = cfg.get("smooth_action",           +1.0)
        self.R_RED_LIGHT_STOP     = cfg.get("red_light_stop",          +3.0)
        self.R_RED_LIGHT_VIOL     = cfg.get("red_light_violation",    -50.0)
        self.R_GOAL               = cfg.get("goal_reached",          +100.0)

        # Thresholds
        self.COLLISION_DIST_THRESH = 0.85    # state[2] > this → collision
        self.SAFE_DIST_THRESH      = 0.60    # state[2] > this → too close
        self._prev_action: Optional[int] = None

    def compute(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        done: bool,
        goal_reached: bool = False,
    ) -> RewardInfo:
        info = RewardInfo()

        nearest_dist  = float(state[2])
        tl_detected   = float(state[7]) > 0.5
        tl_red        = float(state[8]) > 0.5
        ego_speed     = float(state[17])
        collision_flag = float(state[19]) > 0.5

        # ── Collision ─────────────────────────────────────────────────────────
        if collision_flag or (nearest_dist > self.COLLISION_DIST_THRESH):
            info.collision = self.R_COLLISION
            info.total = self.R_COLLISION
            self._prev_action = action
            return info          # dominant negative reward — end early

        # ── Safe distance violation ───────────────────────────────────────────
        if nearest_dist > self.SAFE_DIST_THRESH and action == ACTION_ACCELERATE:
            info.safe_distance = self.R_SAFE_DIST_VIOL

        # ── Traffic light compliance ──────────────────────────────────────────
        if tl_detected and tl_red:
            if action == ACTION_STOP or action == ACTION_DECELERATE:
                info.traffic_light = self.R_RED_LIGHT_STOP
            elif action == ACTION_ACCELERATE:
                info.traffic_light = self.R_RED_LIGHT_VIOL
        
        # ── Forward progress ──────────────────────────────────────────────────
        if action == ACTION_ACCELERATE and nearest_dist < self.SAFE_DIST_THRESH:
            info.forward_progress = self.R_FORWARD_PROGRESS * ego_speed
        elif action == ACTION_DECELERATE and nearest_dist > self.SAFE_DIST_THRESH:
            # Unnecessary deceleration
            info.forward_progress = -self.R_FORWARD_PROGRESS * 0.3

        # ── Lane keeping ──────────────────────────────────────────────────────
        ego_lane_norm = float(state[18])   # [0,1], 0.5 = center
        deviation = abs(ego_lane_norm - 0.5) * 2   # [0,1], 0 = centered
        info.lane_keeping = self.R_LANE_KEEPING * (1.0 - deviation)

        # ── Smooth driving ────────────────────────────────────────────────────
        if self._prev_action is not None:
            is_sudden = (
                (self._prev_action == ACTION_ACCELERATE and action == ACTION_STOP) or
                (self._prev_action == ACTION_STOP and action == ACTION_ACCELERATE) or
                (self._prev_action == ACTION_LANE_CHANGE_LEFT and action == ACTION_LANE_CHANGE_RIGHT) or
                (self._prev_action == ACTION_LANE_CHANGE_RIGHT and action == ACTION_LANE_CHANGE_LEFT)
            )
            info.smooth_action = -self.R_SMOOTH if is_sudden else self.R_SMOOTH

        # ── Goal reached ──────────────────────────────────────────────────────
        if goal_reached:
            info.goal = self.R_GOAL

        info.total = (
            info.collision
            + info.safe_distance
            + info.lane_keeping
            + info.forward_progress
            + info.smooth_action
            + info.traffic_light
            + info.goal
        )

        self._prev_action = action
        return info

    def reset(self):
        """Call at the start of each new episode."""
        self._prev_action = None

    @staticmethod
    def from_config(cfg: dict) -> "RewardFunction":
        return RewardFunction(cfg.get("environment", {}).get("rewards", {}))
