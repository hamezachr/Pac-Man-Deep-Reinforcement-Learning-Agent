from __future__ import annotations

import argparse
import asyncio
import base64
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import websockets
from websockets.exceptions import ConnectionClosed

from .agent_dqn import DQNAgent
from .checkpoints import CheckpointPaths, load_checkpoint, maybe_latest, save_checkpoint
from .config import DQNConfig, ServerConfig


def decode_gray84_b64(s: str) -> np.ndarray:
    raw = base64.b64decode(s.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size != 84 * 84:
        raise ValueError(f"expected 7056 bytes, got {arr.size}")
    return arr.reshape(84, 84)


@dataclass
class Session:
    obs_mode: str = "state"
    num_actions: int = 4
    last_obs: Optional[np.ndarray] = None
    last_action: Optional[int] = None
    frame_stack: deque[np.ndarray] = None
    ep_return: float = 0.0
    ep_len: int = 0

    def __post_init__(self) -> None:
        if self.frame_stack is None:
            self.frame_stack = deque(maxlen=4)


class TrainerServer:
    def __init__(
        self,
        device: str,
        dqn_cfg: DQNConfig,
        checkpoint_dir: str,
        resume: bool,
        save_every_steps: int,
        tensorboard: bool,
        evo_population: int,
        evo_episodes_per_agent: int,
        evo_sigma: float,
    ):
        self.device = device
        self.dqn_cfg = dqn_cfg
        self.agent: Optional[DQNAgent] = None
        self.writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter()
        self.ckpt = CheckpointPaths(dir=Path(checkpoint_dir))
        self.resume = resume
        self.save_every_steps = int(save_every_steps)
        self.env_steps = 0
        self.best_return = float("-inf")
        self.episodes = 0
        self.evo_population = int(evo_population)
        self.evo_episodes_per_agent = int(evo_episodes_per_agent)
        self.evo_sigma = float(evo_sigma)
        self.evo_enabled = self.evo_population > 0
        self.evo_gen = 0
        self.evo_agent_idx = 0
        self.evo_agent_ep = 0
        self.evo_states: Optional[list[dict[str, torch.Tensor]]] = None
        self.evo_fitness_sum: Optional[list[float]] = None
        self.evo_fitness_n: Optional[list[int]] = None
        self.evo_best_score = float("-inf")
        self.evo_best_state: Optional[dict[str, torch.Tensor]] = None

    def _clone_q_state(self) -> dict[str, torch.Tensor]:
        assert self.agent is not None
        return {k: v.detach().clone() for k, v in self.agent.q.state_dict().items()}

    def _mutate_state(self, base: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in base.items():
            if not torch.is_floating_point(v):
                out[k] = v.detach().clone()
                continue
            noise = torch.randn_like(v) * self.evo_sigma
            out[k] = (v + noise).detach().clone()
        return out

    def _load_q_state(self, q_state: dict[str, torch.Tensor]) -> None:
        assert self.agent is not None
        self.agent.q.load_state_dict(q_state)
        self.agent.q_target.load_state_dict(q_state)

    def _ensure_evolution(self) -> None:
        if not self.evo_enabled:
            return
        if self.evo_states is not None:
            return
        base = self._clone_q_state()
        self.evo_states = [base]
        for _ in range(self.evo_population - 1):
            self.evo_states.append(self._mutate_state(base))
        self.evo_fitness_sum = [0.0 for _ in range(self.evo_population)]
        self.evo_fitness_n = [0 for _ in range(self.evo_population)]
        self.evo_agent_idx = 0
        self.evo_agent_ep = 0
        self._load_q_state(self.evo_states[self.evo_agent_idx])

    def _evo_on_episode_end(self, ep_return: float) -> None:
        if not self.evo_enabled or self.evo_states is None or self.evo_fitness_sum is None or self.evo_fitness_n is None:
            return
        i = int(self.evo_agent_idx)
        self.evo_fitness_sum[i] += float(ep_return)
        self.evo_fitness_n[i] += 1
        self.evo_agent_ep += 1
        if self.evo_agent_ep < self.evo_episodes_per_agent:
            return

        self.evo_agent_idx += 1
        self.evo_agent_ep = 0

        if self.evo_agent_idx < self.evo_population:
            self._load_q_state(self.evo_states[self.evo_agent_idx])
            return

        best_idx = 0
        best_score = float("-inf")
        for j in range(self.evo_population):
            n = max(1, int(self.evo_fitness_n[j]))
            s = float(self.evo_fitness_sum[j]) / float(n)
            if s > best_score:
                best_score = s
                best_idx = j

        best_state = self.evo_states[best_idx]
        if best_score > self.evo_best_score:
            self.evo_best_score = float(best_score)
            self.evo_best_state = {k: v.detach().clone() for k, v in best_state.items()}

        self.evo_states = [best_state]
        for _ in range(self.evo_population - 1):
            self.evo_states.append(self._mutate_state(best_state))
        self.evo_fitness_sum = [0.0 for _ in range(self.evo_population)]
        self.evo_fitness_n = [0 for _ in range(self.evo_population)]
        self.evo_gen += 1
        self.evo_agent_idx = 0
        self.evo_agent_ep = 0
        self._load_q_state(self.evo_states[self.evo_agent_idx])

    def _ensure_agent(self, obs_mode: str, obs_dim: int, num_actions: int) -> None:
        if self.agent is not None:
            if self.agent.obs_mode != obs_mode:
                self.agent = None
            elif int(self.agent.num_actions) != int(num_actions):
                self.agent = None
            elif obs_mode != "pixels" and int(self.agent.obs_dim) != int(obs_dim):
                self.agent = None
            else:
                return

        self.agent = DQNAgent(obs_mode=obs_mode, obs_dim=obs_dim, num_actions=num_actions, device=self.device, cfg=self.dqn_cfg)
        if self.resume:
            p = maybe_latest(self.ckpt.dir)
            if p is not None:
                d = load_checkpoint(p, map_location=str(self.device))
                self.best_return = float(d.get("best_return", self.best_return))
                self.episodes = int(d.get("episodes", self.episodes))
                self.env_steps = int(d.get("env_steps", self.env_steps))
                self.agent.load_state_dict(d["agent"])
        self._ensure_evolution()

    def _obs_from_msg(self, session: Session, msg: dict[str, Any]) -> np.ndarray:
        obs_mode = msg.get("obs_mode") or session.obs_mode
        if obs_mode == "pixels":
            payload = msg["obs"]
            frame = decode_gray84_b64(payload["gray84_b64"])
            session.frame_stack.append(frame)
            while len(session.frame_stack) < 4:
                session.frame_stack.append(frame)
            stacked = np.stack(list(session.frame_stack), axis=0)
            return stacked.astype(np.uint8)
        obs = np.asarray(msg["obs"], dtype=np.float32)
        return obs

    async def handler(self, ws: websockets.WebSocketServerProtocol) -> None:
        session = Session()
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue

                t = msg.get("type")
                if t == "hello":
                    session.obs_mode = msg.get("obs_mode", "state")
                    session.num_actions = int(msg.get("action_space", 4))
                    try:
                        await ws.send(json.dumps({"type": "action", "action": 1, "q_values": [0, 0, 0, 0], "info": {"ready": 1}}))
                    except ConnectionClosed:
                        return
                    continue

                if t != "step":
                    continue

                obs = self._obs_from_msg(session, msg)
                obs_mode = msg.get("obs_mode") or session.obs_mode
                if obs_mode != session.obs_mode:
                    session.last_obs = None
                    session.last_action = None
                    session.frame_stack.clear()
                session.obs_mode = obs_mode
                self._ensure_agent(obs_mode=obs_mode, obs_dim=int(obs.size) if obs_mode != "pixels" else 0, num_actions=session.num_actions)

                reward = float(msg.get("reward", 0.0))
                done = bool(int(msg.get("done", 0)))
                score = float(msg.get("score", 0.0))
                train = bool(int(msg.get("train", 1)))
                greedy = bool(int(msg.get("greedy", 0)))
                action_mask = msg.get("action_mask")
                expert_action = msg.get("expert_action", None)
                prev_action = msg.get("prev_action", None)
                self.env_steps += 1
                if self.evo_enabled:
                    train = False
                    greedy = True

                session.ep_return += reward
                session.ep_len += 1

                if train and session.last_obs is not None:
                    a_prev = None
                    if prev_action is not None:
                        try:
                            a_prev = int(prev_action)
                        except Exception:
                            a_prev = None
                    if a_prev is None and session.last_action is not None:
                        a_prev = int(session.last_action)
                    if a_prev is not None:
                        if np.asarray(session.last_obs).shape != np.asarray(obs).shape:
                            session.last_obs = None
                            session.last_action = None
                            session.frame_stack.clear()
                        else:
                            self.agent.observe(session.last_obs, a_prev, reward, obs, done)

                step_res = self.agent.select_action(obs, greedy=greedy, action_mask=action_mask)
                loss = self.agent.maybe_train() if train else None
                step_res.loss = loss

                session.last_obs = obs
                chosen_action = int(step_res.action)
                policy = "dqn"
                if self.evo_enabled:
                    policy = "evo"
                if train and (not greedy) and expert_action is not None and action_mask is not None:
                    try:
                        ea = int(expert_action)
                        mask = np.asarray(action_mask, dtype=np.int32).reshape(-1)
                        if 0 <= ea < session.num_actions and mask.size >= session.num_actions and mask[ea] > 0:
                            beta = 0.05 + 0.8 * float(np.exp(-self.env_steps / 20000.0))
                            if self.agent.rng.random() < beta:
                                chosen_action = ea
                                policy = "expert"
                    except Exception:
                        pass
                session.last_action = chosen_action

                if train:
                    if self.writer is not None:
                        if loss is not None:
                            self.writer.add_scalar("train/loss", loss, self.agent.step)
                        self.writer.add_scalar("train/epsilon", step_res.epsilon, self.agent.step)
                        self.writer.add_scalar("env/score", score, self.agent.step)
                        self.writer.add_scalar("env/reward", reward, self.agent.step)
                    if self.save_every_steps > 0 and (self.env_steps % self.save_every_steps == 0):
                        payload = {
                            "agent": self.agent.state_dict(),
                            "best_return": self.best_return,
                            "episodes": self.episodes,
                            "env_steps": self.env_steps,
                        }
                        save_checkpoint(self.ckpt.latest, payload)

                out = {
                    "type": "action",
                    "action": int(chosen_action),
                    "q_values": step_res.q_values,
                    "info": {
                        "epsilon": step_res.epsilon,
                        "loss": step_res.loss,
                        "step": self.agent.step,
                        "train": 1 if train else 0,
                        "greedy": 1 if greedy else 0,
                        "expert": expert_action,
                        "policy": policy,
                        "evo": {
                            "enabled": 1 if self.evo_enabled else 0,
                            "gen": int(self.evo_gen),
                            "agent": int(self.evo_agent_idx),
                            "population": int(self.evo_population),
                            "agent_ep": int(self.evo_agent_ep),
                            "episodes_per_agent": int(self.evo_episodes_per_agent),
                            "best": float(self.evo_best_score) if self.evo_enabled else None,
                        },
                    },
                }
                try:
                    await ws.send(json.dumps(out))
                except ConnectionClosed:
                    return

                if done:
                    self.episodes += 1
                    if train:
                        if self.writer is not None:
                            self.writer.add_scalar("episode/return", session.ep_return, self.agent.step)
                            self.writer.add_scalar("episode/length", session.ep_len, self.agent.step)
                            self.writer.add_scalar("episode/final_score", score, self.agent.step)
                            self.writer.flush()

                    if train:
                        payload = {
                            "agent": self.agent.state_dict(),
                            "best_return": self.best_return,
                            "episodes": self.episodes,
                            "env_steps": self.env_steps,
                        }
                        save_checkpoint(self.ckpt.latest, payload)
                        if session.ep_return > self.best_return:
                            self.best_return = float(session.ep_return)
                            payload["best_return"] = self.best_return
                            save_checkpoint(self.ckpt.best, payload)

                    session.last_obs = None
                    session.last_action = None
                    session.frame_stack.clear()
                    if self.evo_enabled:
                        self._evo_on_episode_end(session.ep_return)
                    session.ep_return = 0.0
                    session.ep_len = 0
        except ConnectionClosed:
            return


async def main_async(
    host: str,
    port: int,
    device: str,
    checkpoint_dir: str,
    resume: bool,
    save_every_steps: int,
    tensorboard: bool,
    evo_population: int,
    evo_episodes_per_agent: int,
    evo_sigma: float,
) -> None:
    server = TrainerServer(
        device=device,
        dqn_cfg=DQNConfig(),
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        save_every_steps=save_every_steps,
        tensorboard=tensorboard,
        evo_population=evo_population,
        evo_episodes_per_agent=evo_episodes_per_agent,
        evo_sigma=evo_sigma,
    )
    async with websockets.serve(server.handler, host, port, max_size=2**24, ping_interval=None):
        print(f"RL server listening on ws://{host}:{port}")
        if evo_population and evo_population > 0:
            print(f"Evolution mode enabled: population={evo_population}, episodes/agent={evo_episodes_per_agent}, sigma={evo_sigma}")
        await asyncio.Future()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=ServerConfig().host)
    p.add_argument("--port", type=int, default=ServerConfig().port)
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every-steps", type=int, default=20000)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--evo-population", type=int, default=0)
    p.add_argument("--evo-episodes-per-agent", type=int, default=2)
    p.add_argument("--evo-sigma", type=float, default=0.02)
    args = p.parse_args()
    asyncio.run(
        main_async(
            args.host,
            args.port,
            args.device,
            args.checkpoint_dir,
            args.resume,
            args.save_every_steps,
            args.tensorboard,
            args.evo_population,
            args.evo_episodes_per_agent,
            args.evo_sigma,
        )
    )


if __name__ == "__main__":
    main()
