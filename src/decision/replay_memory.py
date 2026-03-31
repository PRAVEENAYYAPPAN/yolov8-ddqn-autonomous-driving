"""
Replay Memory Buffer
====================
Stores (state, action, reward, next_state, done) tuples and
provides random mini-batch sampling for DDQN training.
"""

from __future__ import annotations
import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


class ReplayMemory:
    """
    Fixed-size circular replay buffer.

    Parameters
    ----------
    capacity  : Maximum number of transitions to store.
    state_dim : Dimensionality of the state vectors.
    """

    def __init__(self, capacity: int, state_dim: int):
        self.capacity = capacity
        self.state_dim = state_dim
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a single experience tuple."""
        self.buffer.append((
            state.astype(np.float32),
            int(action),
            float(reward),
            next_state.astype(np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch.

        Returns
        -------
        Tuple of (states, actions, rewards, next_states, dones) tensors.
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t      = torch.FloatTensor(np.array(states))
        actions_t     = torch.LongTensor(np.array(actions))
        rewards_t     = torch.FloatTensor(np.array(rewards))
        next_states_t = torch.FloatTensor(np.array(next_states))
        dones_t       = torch.BoolTensor(np.array(dones))

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, min_size: int) -> bool:
        return len(self.buffer) >= min_size

    def save(self, path: str) -> None:
        """Persist the buffer to disk (numpy compressed format)."""
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for s, a, r, ns, d in self.buffer:
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)
        np.savez_compressed(
            path,
            states=np.array(states, dtype=np.float32),
            actions=np.array(actions, dtype=np.int32),
            rewards=np.array(rewards, dtype=np.float32),
            next_states=np.array(next_states, dtype=np.float32),
            dones=np.array(dones, dtype=bool),
        )
        print(f"[ReplayMemory] Saved {len(self.buffer)} transitions → {path}")

    def load(self, path: str) -> None:
        """Load previously saved buffer."""
        data = np.load(path)
        self.buffer.clear()
        n = len(data["states"])
        for i in range(n):
            self.buffer.append((
                data["states"][i],
                int(data["actions"][i]),
                float(data["rewards"][i]),
                data["next_states"][i],
                bool(data["dones"][i]),
            ))
        print(f"[ReplayMemory] Loaded {n} transitions from {path}")
