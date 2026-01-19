# Pac‑Man AI Project — A to Z Presentation

## What This Is
- A faithful HTML5 remake of Pac‑Man with an integrated Deep Reinforcement Learning (RL) pipeline.
- JavaScript runs the game and exposes observations; Python (PyTorch) runs a DQN trainer over WebSocket.
- Includes overlays, fast training runner, checkpoints, and evaluation tools.

## High‑Level Architecture
- Game engine (JavaScript) renders, updates actors, and computes observations.
- RL bridge (JavaScript) sends decision‑point events to Python and applies returned actions.
- Trainer server (Python) runs DQN to select actions, logs training, and saves checkpoints.

## Core Data Flow
1. JS computes observation + reward at decision points (tile centers or episode end).
2. JS sends a “step” message with:
   - obs_mode + obs payload (state or pixels)
   - action_mask (legal turns)
   - expert_action (safe heuristic suggestion)
   - prev_action (what Pac‑Man actually did previously)
   - reward (accumulated since last decision)
3. Python selects action with DQN + respects action_mask; optionally mixes in expert action early.
4. JS applies the action and draws overlays (applied vs server action, path preview, WS lag).

## Key Modules
- Game engine:
  - States and play loop: [states.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/states.js)
  - Player steering and tile logic: [Player.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/Player.js)
  - Ghost behavior and commander: [ghostCommander.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/ghostCommander.js)
- RL integration (JavaScript):
  - Environment and reward: [env.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/env.js)
  - Bridge (WebSocket client): [bridge.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/bridge.js)
  - Index (decision timing, masks, safety): [index.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/index.js)
  - Fast runner + evaluation: [runner.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/runner.js)
  - Overlay HUD: [overlay.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/overlay.js)
  - Pixel capture (84×84 gray): [obs_pixels.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/rl/obs_pixels.js)
- Trainer (Python, PyTorch):
  - DQN agent logic: [agent_dqn.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/agent_dqn.py)
  - Models (MLP/CNN): [mlp.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/models/mlp.py), [cnn.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/models/cnn.py)
  - Replay buffer: [replay_buffer.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/replay_buffer.py)
  - WebSocket server: [server.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/server.py)
  - Config: [config.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/config.py)
  - Checkpoints: [checkpoints.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/checkpoints.py)

## Observations
- State mode:
  - Level, score, lives
  - Pac‑Man tile/dir, energizer flag
  - Ghost tiles/dirs/modes/scared/elroy
  - Threat distance feature
- Pixels mode:
  - 84×84 grayscale stack of 4 frames (Atari‑style)

## Action Space
- Four discrete actions: UP, RIGHT, DOWN, LEFT.
- Action mask ensures only legal turns are chosen at intersections.

## Reward Shaping
- Base reward:
  - Delta score (pellets/fruit/energizers)
  - Survival reward (configurable small positive)
  - Terminal bonus/penalty for win/death
- Rewards are accumulated between decision points and sent in one step.

## Safety Layer (Client‑Side)
- If server lags or suggests a path leading into a ghost imminently:
  - Choose a legal direction that increases pellet intake and maximizes distance to non‑scared ghosts.
- Overlays show:
  - Applied action vs server action
  - Current path to tile center (yellow dashed), next turn (solid green)
  - WebSocket status and lag

## DQN Agent
- For state mode: MLP Q‑network.
- For pixel mode: Atari‑style CNN.
- Double‑DQN target computation (online argmax with target evaluation).
- Epsilon‑greedy with environment‑step‑based decay.
- Gradient clipping, target network updates, replay buffer sampling.

## Expert‑Guided Mixing (Server‑Side)
- Early training mixes in expert_action with high probability; probability decays with environment steps.
- Always respects action_mask so invalid turns are suppressed in both random and greedy selections.

## Checkpointing
- Saved to `checkpoints/latest.pt` and `checkpoints/best.pt`.
- Resume with `--resume`.
- Utilities: [checkpoints.py](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/ai_pacman/checkpoints.py)

## Fast Training Runner
- Start/Stop with `T`.
- Adjustable `stepsPerYield` and render throttling.
- Evaluation harness:
  - Greedy runs across ghost variants
  - Metrics: win rate and score per minute

## Overlays
- AI status, applied vs server action, confidence, reward terms, epsilon, loss, policy (expert/dqn), WS status/lag.
- Path view:
  - Yellow dashed: move to tile center (current)
  - Solid green: next intended turn

## How To Run (Play)
- Start a local web server: `python -m http.server 8000`
- Open:
  - `http://127.0.0.1:8000/index.htm` (bundled)
  - `http://127.0.0.1:8000/debug.htm` (dev)
- Controls:
  - Arrows / swipe to steer
  - Escape menu, End pause

## How To Run (RL)
- Install Python deps: `pip install -r requirements.txt`
- Start trainer: `python -m ai_pacman.server`
  - Optional: `--resume`, `--checkpoint-dir`, `--tensorboard`
- Open `http://127.0.0.1:8000/debug.htm`
- Keys:
  - `T` start runner, `O` overlay, `I` state/pixels, `K` reset
- TensorBoard (optional):
  - `tensorboard --logdir runs` → open printed URL

## Troubleshooting
- If EPS stays near 1.0:
  - Ensure server is running and WS lag is small in overlay.
  - Start fresh (clean checkpoints) to reset environment‑step counter.
- If green line seems “wrong”:
  - It is the next turn from the tile center; current movement to center is the yellow dashed segment.
- If server errors on disconnect:
  - Server includes guards; restart `python -m ai_pacman.server` and refresh `debug.htm`.

## Extensibility Ideas
- Dueling heads and PER for faster convergence.
- N‑step returns and frame‑skip for pixels.
- Short lookahead (MPC‑style) at intersections blended with Q‑values.
- Curriculum: start with easier ghost variants, ramp difficulty.

