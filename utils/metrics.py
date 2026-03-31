"""
Metrics & Evaluation
=====================
Tracks, computes, and plots training metrics for both
the YOLOv8 perception module and the DDQN decision module.
"""

from __future__ import annotations
import json
from collections import deque
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# DDQN Training Tracker
# ─────────────────────────────────────────────────────────────────────────────

class DDQNMetrics:
    """Records per-episode statistics during DDQN training."""

    def __init__(self, window: int = 100):
        self.window = window
        self.episodes: List[int] = []
        self.rewards:  List[float] = []
        self.epsilons: List[float] = []
        self.losses:   List[float] = []
        self.lengths:  List[int] = []
        self.collisions: List[int] = []
        self._reward_window = deque(maxlen=window)
        self.best_avg_reward = float("-inf")

    def record(
        self,
        episode: int,
        reward: float,
        epsilon: float,
        loss: Optional[float],
        length: int,
        collision: bool,
    ) -> float:
        """Store metrics and return current rolling average reward."""
        self.episodes.append(episode)
        self.rewards.append(reward)
        self.epsilons.append(epsilon)
        self.losses.append(loss if loss is not None else 0.0)
        self.lengths.append(length)
        self.collisions.append(int(collision))
        self._reward_window.append(reward)
        avg = float(np.mean(self._reward_window))
        if avg > self.best_avg_reward:
            self.best_avg_reward = avg
        return avg

    def save(self, path: str) -> None:
        data = {
            "episodes":   self.episodes,
            "rewards":    self.rewards,
            "epsilons":   self.epsilons,
            "losses":     self.losses,
            "lengths":    self.lengths,
            "collisions": self.collisions,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "DDQNMetrics":
        with open(path) as f:
            data = json.load(f)
        m = cls()
        m.episodes   = data["episodes"]
        m.rewards    = data["rewards"]
        m.epsilons   = data["epsilons"]
        m.losses     = data["losses"]
        m.lengths    = data["lengths"]
        m.collisions = data["collisions"]
        m._reward_window = deque(m.rewards[-m.window:], maxlen=m.window)
        return m

    def plot(self, save_path: str) -> None:
        """Generate and save a training dashboard figure."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle("DDQN Training Metrics", fontsize=15, fontweight="bold")

        ep = self.episodes
        roll = [
            float(np.mean(self.rewards[max(0, i-99):i+1]))
            for i in range(len(self.rewards))
        ]

        # ── Episode reward ────────────────────────────────────────────────────
        ax = axes[0, 0]
        ax.plot(ep, self.rewards, alpha=0.3, color="#4C9BE8", linewidth=0.8, label="Raw")
        ax.plot(ep, roll, color="#E84C4C", linewidth=1.8, label="100-ep avg")
        ax.set_title("Episode Reward"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
        ax.legend(); ax.grid(alpha=0.3)

        # ── Epsilon ───────────────────────────────────────────────────────────
        ax = axes[0, 1]
        ax.plot(ep, self.epsilons, color="#F5A623", linewidth=1.5)
        ax.set_title("Exploration Rate (ε)"); ax.set_xlabel("Episode"); ax.set_ylabel("ε")
        ax.grid(alpha=0.3)

        # ── Loss ─────────────────────────────────────────────────────────────
        ax = axes[1, 0]
        smoothed_loss = [
            float(np.mean(self.losses[max(0, i-49):i+1]))
            for i in range(len(self.losses))
        ]
        ax.plot(ep, smoothed_loss, color="#7ED321", linewidth=1.5)
        ax.set_title("Training Loss (50-ep smooth)"); ax.set_xlabel("Episode"); ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)

        # ── Collision rate ────────────────────────────────────────────────────
        ax = axes[1, 1]
        collision_rate = [
            float(np.mean(self.collisions[max(0, i-99):i+1])) * 100
            for i in range(len(self.collisions))
        ]
        ax.plot(ep, collision_rate, color="#BD10E0", linewidth=1.5)
        ax.set_title("Collision Rate (100-ep avg %)"); ax.set_xlabel("Episode"); ax.set_ylabel("Rate (%)")
        ax.grid(alpha=0.3)

        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Metrics] Training plot saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation summary (replicates Table 1 from paper)
# ─────────────────────────────────────────────────────────────────────────────

def print_cv_table(fold_metrics: List[dict]) -> None:
    """
    Pretty-print cross-validation results table like Table 1 in the paper.

    fold_metrics: list of dicts with keys precision, recall, map50, accuracy
    """
    header = f"{'Fold':>6} | {'Precision (%)':>14} | {'Recall (%)':>10} | {'mAP@0.5':>8} | {'Accuracy (%)':>13}"
    sep = "─" * len(header)
    print(sep)
    print(header)
    print(sep)
    precs, recs, maps, accs = [], [], [], []
    for i, m in enumerate(fold_metrics, 1):
        p  = m.get("precision", 0) * 100
        r  = m.get("recall", 0) * 100
        mp = m.get("map50", 0)
        a  = m.get("accuracy", 0) * 100
        precs.append(p); recs.append(r); maps.append(mp); accs.append(a)
        print(f"{i:>6} | {p:>14.2f} | {r:>10.2f} | {mp:>8.3f} | {a:>13.2f}")
    print(sep)
    print(f"{'Avg':>6} | {np.mean(precs):>14.2f} | {np.mean(recs):>10.2f} | {np.mean(maps):>8.3f} | {np.mean(accs):>13.2f}")
    print(sep)
