## Constraints & Approach
- The current Pac-Man implementation is JavaScript/Canvas (game loop in [executive.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/executive.js), gameplay step in [states.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/states.js#L1321-L1392)).
- To satisfy “Python + PyTorch/TensorFlow” while keeping the existing game, the most robust architecture is: **JS runs the environment + visualization; Python runs the RL training (DQN + CNN)**.
- Actions are naturally “direction inputs” via [Player.setInputDir](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/Player.js#L96-L104) (Up/Down/Left/Right). “Power pellet timing” is achieved by movement policy (choosing when to enter pellet tiles).

## Architecture (Modular)
- **JS (Environment + UI)**
  - `EnvCore`: reset/step/done detection, reward emission, observation extraction.
  - `ObsProviders`: (A) pixel frames from canvas, (B) structured state tensor for debugging/ablations.
  - `Bridge`: WebSocket client that exchanges `{obs, reward, done, info}` ⇄ `{action, q_values, debug}` with Python.
  - `VizOverlay`: renders path prediction, threat levels, confidence/Q-values, live reward terms.
- **Python (RL + Metrics)**
  - `Agent`: DQN-family agent (Double DQN + Dueling + target network + epsilon schedule).
  - `CNNEncoder`: Atari-style CNN for visual input (stacked frames).
  - `ReplayBuffer`: prioritized (optional) + n-step returns (optional).
  - `Trainer`: runs episodes, checkpoints, evaluation, TensorBoard logging.
  - `Dashboard`: TensorBoard as primary; optional lightweight web dashboard if desired.

## Environment Hook Points (JS)
- **Action injection**: at the top of `playState.update` before actor updates ([states.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/states.js#L1321-L1390)), call `agentBridge.maybeAct()` which sets `pacman.setInputDir(DIR_*)`.
- **Terminal detection**:
  - Death: `switchState(deadState)` from collision ([states.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/states.js#L1303-L1317)).
  - Win/level-clear: `switchState(finishState)` when `map.allDotsEaten()` ([states.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/states.js#L1372-L1377)).
- **Speed control**:
  - Slow-motion analysis: use existing `executive.setUpdatesPerSecond(ups)` ([executive.js](file:///c:/Users/hamza/Downloads/Nouveau%20dossier%20(89)/pacman-master/src/executive.js#L112-L120)).
  - Fast training: add a “training runner” mode that bypasses requestAnimationFrame and calls `state.update()` in a tight loop, rendering only every N steps (or not at all).

## Observations (CNN + Optional State Features)
- **Pixel observation (required)**:
  - Extract from canvas (`canvas.getContext('2d').getImageData(...)`), downsample to 84×84, grayscale, **stack last 4 frames**.
  - Include minimal extra channels optionally (e.g., binary dot map / energizer timer) behind a switch so you can remain “visual-first”.
- **Structured observation (optional, for speed/debugging)**:
  - Tile-grid tensors: walls/dots/energizers + actor positions + ghost modes/scared timers.
  - Used for faster iteration and to validate reward shaping/termination logic.

## Reward Function (Shaped, With Decomposed Terms)
- `r_score`: Δscore each step (aligns with “score maximization”).
- `r_survival`: small + per-step survival reward (aligns with “survival time”).
- `r_death`: large terminal penalty on death.
- `r_win`: large terminal reward on level completion.
- `r_ghost_avoid`: penalty proportional to threat (e.g., exp(-dist_to_nearest_danger_ghost)).
- `r_pellet_effectiveness`:
  - reward for eating ghosts while energized,
  - penalty for wasting energizer (e.g., energizer expires with no ghost interactions),
  - optional reward for starting energizer when ghosts within k tiles.
- All terms are logged separately and shown live in the overlay (“real-time reward tracking”).

## DQN Implementation Details (Python / PyTorch)
- **Network**: CNN encoder → (optional) dueling heads → Q-values for 4 actions.
- **Stabilization**: target network updates, Double DQN action selection, gradient clipping.
- **Exploration**: epsilon-greedy with schedule; evaluation runs with epsilon=0.
- **Batching**: frame-skip configurable; replay warm-up before learning.

## Training UX (Display + Dashboard)
- **In-game training display (browser)**:
  - Color-coded predicted path for the chosen action (short horizon BFS).
  - Ghost threat indicators (per-ghost ring/heat + numeric threat).
  - Decision confidence: softmax over Q-values or (Q_best − Q_second) margin.
  - Live reward bar: shows each reward component per step and episode totals.
- **Real-time statistics dashboard**:
  - Primary: TensorBoard logs (episode reward, win rate, score/min, loss, Q stats).
  - On-page mini-dashboard: rolling win/loss, score trend, epsilon, steps/sec.
- **Adjustable training speed**:
  - UI slider controls steps-per-render and/or manual “pause/step” for analysis.

## Adaptive Learning to New Ghost Behaviors
- Add “ghost behavior randomization” per episode:
  - Randomize scatter/chase timing schedules,
  - increase scared random-turn probability,
  - optionally swap targeting heuristics (e.g., perturb `Ghost.getTargetTile` inputs),
  - seed control for reproducibility.
- Evaluate on a held-out set of behavior configs to verify generalization.

## Checkpoints, Save/Load, and Evaluation
- **Checkpointing**: save `model.pt`, optimizer state, epsilon, global step every N episodes; keep “best” by win rate.
- **Resume**: load latest checkpoint and continue.
- **Evaluation harness**:
  - run M episodes per ghost-config bucket, report win rate and score/min.
  - goal gate: ≥95% win rate across all configured patterns.

## File/Module Plan (What Will Be Added)
- **New JS modules** (under `src/rl/`):
  - `bridge.js` (WebSocket protocol + action application)
  - `env.js` (reset/step/obs/reward/done)
  - `obs_pixels.js` (frame capture + preprocessing)
  - `overlay.js` (path prediction, threat, confidence, reward UI)
  - `runner.js` (fast training stepping vs render stepping)
- **New Python package** (e.g., `ai_pacman/`):
  - `server.py` (WebSocket server)
  - `trainer.py` (training loop)
  - `agent_dqn.py`, `models/cnn.py`, `replay_buffer.py`, `metrics.py`, `checkpoints.py`
  - `config.yaml` or `config.py` (all tunables)
  - `requirements.txt`

## Verification Plan
- Smoke test: JS client connects to Python; single step round-trip works.
- Episode test: run 10 episodes, ensure reward terms, done flags, checkpoints, and TensorBoard metrics update.
- Performance test: confirm fast runner achieves >X steps/sec without rendering; confirm overlay works when enabled.

If you confirm this plan, I’ll implement the JS↔Python bridge, the PyTorch DQN+Cnn agent, the training runner (slow/fast), the visual overlays, checkpointing, and the evaluation harness end-to-end.