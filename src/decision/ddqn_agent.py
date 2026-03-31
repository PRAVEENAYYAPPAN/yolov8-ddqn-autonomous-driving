"""
Double Deep Q-Network (DDQN) Agent
====================================
Implements the decision-making module from the paper.

Key features vs vanilla DQN:
  - Separate online + target networks (eliminates moving-target instability)
  - Action selection via online net, value evaluation via target net
  - Epsilon-greedy exploration with decay
  - Experience replay with random mini-batch sampling
  - Soft or hard target network updates
"""

from __future__ import annotations
import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.decision.replay_memory import ReplayMemory


# ─────────────────────────────────────────────────────────────────────────────
# Neural Network Architecture
# ─────────────────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Fully-connected Q-value network.

    Architecture (matches paper's hidden_layers: [256, 256, 128]):
        Input(state_dim) → Linear(256) → ReLU → Linear(256) → ReLU
                         → Linear(128) → ReLU → Linear(num_actions)
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_layers: List[int] = (256, 256, 128),
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = state_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# DDQN Agent
# ─────────────────────────────────────────────────────────────────────────────

class DDQNAgent:
    """
    Double DQN agent for autonomous driving decision-making.

    Actions
    -------
    0 : Accelerate
    1 : Decelerate
    2 : Lane Change Left
    3 : Lane Change Right
    4 : Stop
    """

    ACTION_NAMES = {
        0: "Accelerate",
        1: "Decelerate",
        2: "Lane Change Left",
        3: "Lane Change Right",
        4: "Stop",
    }

    def __init__(
        self,
        state_dim: int = 20,
        num_actions: int = 5,
        hidden_layers: List[int] = (256, 256, 128),
        dropout: float = 0.0,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_update_freq: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        replay_memory_size: int = 100_000,
        min_replay_size: int = 1_000,
        batch_size: int = 64,
        device: str = "cuda",
    ):
        self.state_dim    = state_dim
        self.num_actions  = num_actions
        self.gamma        = gamma
        self.tau          = tau
        self.target_update_freq = target_update_freq
        self.batch_size   = batch_size
        self.min_replay_size = min_replay_size

        # Exploration
        self.epsilon       = epsilon_start
        self.epsilon_end   = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Device
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[DDQNAgent] Using device: {self.device}")

        # Networks
        self.online_net = QNetwork(state_dim, num_actions, list(hidden_layers), dropout).to(self.device)
        self.target_net = QNetwork(state_dim, num_actions, list(hidden_layers), dropout).to(self.device)
        self._hard_update_target()
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)

        # Replay memory
        self.memory = ReplayMemory(replay_memory_size, state_dim)

        # Counters
        self.steps_done  = 0
        self.updates_done = 0

    # ── Core methods ─────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """
        Epsilon-greedy action selection.
        In eval_mode, always picks greedy (epsilon=0).
        """
        if not eval_mode and random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push a transition into replay memory."""
        self.memory.push(state, action, reward, next_state, done)
        self.steps_done += 1

    def update(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient step (DDQN update).

        Returns the loss value, or None if memory is not ready yet.
        """
        if not self.memory.is_ready(self.min_replay_size):
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)

        # ── DDQN target computation ───────────────────────────────────────────
        # 1. Online net selects the best action for next_state
        with torch.no_grad():
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            # 2. Target net evaluates the Q-value of that action
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            # 3. Bellman target
            targets = rewards + self.gamma * next_q_values * (~dones)

        # ── Current Q-values ──────────────────────────────────────────────────
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Huber loss (smooth L1) ────────────────────────────────────────────
        loss = F.smooth_l1_loss(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.updates_done += 1

        # ── Target network update ─────────────────────────────────────────────
        if self.updates_done % self.target_update_freq == 0:
            self._soft_update_target()

        return float(loss.item())

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q-values for all actions given a state (for analysis)."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.online_net(state_t).cpu().numpy().squeeze()

    # ── Target network updates ────────────────────────────────────────────────

    def _hard_update_target(self) -> None:
        """Copy all weights from online → target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def _soft_update_target(self) -> None:
        """Polyak averaging: θ_target = τ·θ_online + (1−τ)·θ_target."""
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.copy_(self.tau * op.data + (1.0 - self.tau) * tp.data)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online_net":    self.online_net.state_dict(),
            "target_net":    self.target_net.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "epsilon":       self.epsilon,
            "steps_done":    self.steps_done,
            "updates_done":  self.updates_done,
        }, path)
        print(f"[DDQNAgent] Checkpoint saved → {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon      = ckpt.get("epsilon", self.epsilon_end)
        self.steps_done   = ckpt.get("steps_done", 0)
        self.updates_done = ckpt.get("updates_done", 0)
        print(f"[DDQNAgent] Loaded checkpoint from {path}  (ε={self.epsilon:.4f})")

    @staticmethod
    def from_config(cfg: dict) -> "DDQNAgent":
        dc = cfg["ddqn"]
        return DDQNAgent(
            state_dim          = cfg["environment"]["state_dim"],
            num_actions        = cfg["environment"]["num_actions"],
            hidden_layers      = dc["hidden_layers"],
            dropout            = dc["dropout"],
            learning_rate      = dc["learning_rate"],
            gamma              = dc["gamma"],
            tau                = dc["tau"],
            target_update_freq = dc["target_update_freq"],
            epsilon_start      = dc["epsilon_start"],
            epsilon_end        = dc["epsilon_end"],
            epsilon_decay      = dc["epsilon_decay"],
            replay_memory_size = dc["replay_memory_size"],
            min_replay_size    = dc["min_replay_size"],
            batch_size         = dc["batch_size"],
            device             = dc["device"],
        )
