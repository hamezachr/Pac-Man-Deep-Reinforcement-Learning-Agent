from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

from .config import DQNConfig
from .models.cnn import AtariCnn
from .models.mlp import MlpQ
from .replay_buffer import ReplayBuffer


@dataclass
class StepResult:
    action: int
    q_values: list[float]
    epsilon: float
    loss: Optional[float]


class DQNAgent:
    def __init__(self, obs_mode: str, obs_dim: int, num_actions: int, device: str, cfg: DQNConfig):
        self.obs_mode = obs_mode
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.device = torch.device(device)
        self.cfg = cfg

        if obs_mode == "pixels":
            self.q = AtariCnn(in_channels=4, num_actions=num_actions).to(self.device)
            self.q_target = AtariCnn(in_channels=4, num_actions=num_actions).to(self.device)
        else:
            self.q = MlpQ(input_dim=obs_dim, num_actions=num_actions).to(self.device)
            self.q_target = MlpQ(input_dim=obs_dim, num_actions=num_actions).to(self.device)

        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.rb = ReplayBuffer(cfg.replay_size)
        self.rng = np.random.default_rng()
        self.step = 0
        self.env_step = 0

    def epsilon(self) -> float:
        if self.env_step >= self.cfg.eps_decay_steps:
            return self.cfg.eps_end
        t = self.env_step / float(self.cfg.eps_decay_steps)
        return self.cfg.eps_end + (self.cfg.eps_start - self.cfg.eps_end) * (1.0 - t)

    def select_action(self, obs: np.ndarray, greedy: bool = False, action_mask: Optional[np.ndarray] = None) -> StepResult:
        self.env_step += 1
        eps = 0.0 if greedy else self.epsilon()

        with torch.no_grad():
            if self.obs_mode == "pixels":
                x = torch.from_numpy(obs).to(self.device)
                q = self.q(x.unsqueeze(0)).squeeze(0)
            else:
                x = torch.from_numpy(obs).to(self.device).float()
                q = self.q(x.unsqueeze(0)).squeeze(0)

        q_np = q.detach().cpu().numpy()
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=np.int32).reshape(-1)
            if mask.size == self.num_actions and mask.sum() > 0:
                q_np = q_np.copy()
                q_np[mask == 0] = -1e9

        if not greedy and self.rng.random() < eps:
            if action_mask is not None:
                mask = np.asarray(action_mask, dtype=np.int32).reshape(-1)
                valid = np.flatnonzero(mask[: self.num_actions] > 0)
                if valid.size > 0:
                    a = int(valid[int(self.rng.integers(0, valid.size))])
                else:
                    a = int(self.rng.integers(0, self.num_actions))
            else:
                a = int(self.rng.integers(0, self.num_actions))
        else:
            a = int(np.argmax(q_np).item())

        return StepResult(action=a, q_values=[float(v) for v in q_np.tolist()], epsilon=eps, loss=None)

    def observe(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        self.rb.add(obs, action, reward, next_obs, done)

    def maybe_train(self) -> Optional[float]:
        self.step += 1
        if self.step < self.cfg.learn_starts:
            return None
        if self.step % self.cfg.train_every != 0:
            return None
        if len(self.rb) < self.cfg.batch_size:
            return None

        batch = self.rb.sample(self.cfg.batch_size, self.rng)

        if self.obs_mode == "pixels":
            obs = torch.from_numpy(batch.obs).to(self.device)
            next_obs = torch.from_numpy(batch.next_obs).to(self.device)
        else:
            obs = torch.from_numpy(batch.obs).to(self.device).float()
            next_obs = torch.from_numpy(batch.next_obs).to(self.device).float()

        actions = torch.from_numpy(batch.actions).to(self.device).long()
        rewards = torch.from_numpy(batch.rewards).to(self.device).float()
        dones = torch.from_numpy(batch.dones).to(self.device).float()

        q_pred = self.q(obs).gather(1, actions.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            next_actions = torch.argmax(self.q(next_obs), dim=1)
            next_q = self.q_target(next_obs).gather(1, next_actions.view(-1, 1)).squeeze(1)
            target = rewards + (1.0 - dones) * self.cfg.gamma * next_q

        loss = torch.nn.functional.smooth_l1_loss(q_pred, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.max_grad_norm)
        self.opt.step()

        if self.step % self.cfg.target_update_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        return float(loss.detach().cpu().item())

    def state_dict(self) -> dict:
        return {
            "obs_mode": self.obs_mode,
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "step": self.step,
            "env_step": self.env_step,
            "q": self.q.state_dict(),
            "q_target": self.q_target.state_dict(),
            "opt": self.opt.state_dict(),
            "cfg": self.cfg.__dict__,
        }

    def load_state_dict(self, d: dict) -> None:
        self.step = int(d.get("step", 0))
        self.env_step = int(d.get("env_step", d.get("step", 0)))
        self.q.load_state_dict(d["q"])
        self.q_target.load_state_dict(d["q_target"])
        self.opt.load_state_dict(d["opt"])
