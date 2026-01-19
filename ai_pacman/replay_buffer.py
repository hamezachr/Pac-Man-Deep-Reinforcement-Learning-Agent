from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Batch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._next_idx = 0
        self._size = 0

        self._obs: Optional[np.ndarray] = None
        self._actions: Optional[np.ndarray] = None
        self._rewards: Optional[np.ndarray] = None
        self._next_obs: Optional[np.ndarray] = None
        self._dones: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return self._size

    def _ensure(self, obs: np.ndarray, next_obs: np.ndarray) -> None:
        if self._obs is not None:
            return
        self._obs = np.zeros((self.capacity,) + obs.shape, dtype=obs.dtype)
        self._next_obs = np.zeros((self.capacity,) + next_obs.shape, dtype=next_obs.dtype)
        self._actions = np.zeros((self.capacity,), dtype=np.int64)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._dones = np.zeros((self.capacity,), dtype=np.float32)

    def add(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        obs = np.asarray(obs)
        next_obs = np.asarray(next_obs)
        self._ensure(obs, next_obs)

        idx = self._next_idx
        self._obs[idx] = obs
        self._next_obs[idx] = next_obs
        self._actions[idx] = int(action)
        self._rewards[idx] = float(reward)
        self._dones[idx] = 1.0 if done else 0.0

        self._next_idx = (self._next_idx + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        if self._size == 0:
            raise RuntimeError("ReplayBuffer is empty")
        idxs = rng.integers(0, self._size, size=int(batch_size), endpoint=False)
        return Batch(
            obs=self._obs[idxs],
            actions=self._actions[idxs],
            rewards=self._rewards[idxs],
            next_obs=self._next_obs[idxs],
            dones=self._dones[idxs],
        )

