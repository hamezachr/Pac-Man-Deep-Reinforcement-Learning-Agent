from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np
import websockets


async def main_async(url: str, steps: int) -> None:
    rng = np.random.default_rng(0)
    async with websockets.connect(url, max_size=2**24) as ws:
        await ws.send(json.dumps({"type": "hello", "action_space": 4, "obs_mode": "state"}))
        _ = await ws.recv()

        obs = rng.normal(size=(1 + 1 + 1 + 4 + 2 + 4 * 6 + 1,)).astype(np.float32).tolist()
        payload = {
            "type": "step",
            "episode_id": 1,
            "obs_mode": "state",
            "obs": obs,
            "reward": 0.0,
            "done": 0,
            "reward_terms": {"deltaScore": 0, "survival": 0, "terminal": 0},
            "score": 0,
            "level": 1,
            "train": 1,
            "greedy": 0,
        }
        for i in range(steps):
            payload["reward"] = float(rng.normal())
            payload["score"] = int(i)
            payload["done"] = 1 if i == steps - 1 else 0
            await ws.send(json.dumps(payload))
            msg = json.loads(await ws.recv())
            assert msg["type"] == "action"
            assert 0 <= int(msg["action"]) < 4
        await ws.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--steps", type=int, default=50)
    args = p.parse_args()
    asyncio.run(main_async(args.url, args.steps))


if __name__ == "__main__":
    main()
