from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 32
    replay_size: int = 200_000
    learn_starts: int = 1_000
    train_every: int = 1
    target_update_every: int = 2_000
    max_grad_norm: float = 10.0

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20_000


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
