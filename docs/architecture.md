# System Architecture — EMOTISWARM-ML

## Overview
EMOTISWARM-ML is organized into clean, decoupled modules so that reinforcement learning, computational emotion modeling, 3D environment simulation, evaluation, and visualization remain independently testable and easy to explain.

## Processing Pipelines

```mermaid
flowchart LR
    ENV["3D GridWorld Environment"] --> OBS["Local Agent Observation"]
    OBS --> CAT{"Agent Category"}
    CAT -->|"Rational"| QP["Tabular Q-Learning Policy"]
    CAT -->|"Emotional (Single / Blended)"| OCC["OCC Emotion Appraisal & Blending"]
    OCC --> MOD["Emotion-Modulated Q Policy"]
    QP --> ACT["Action Selection"]
    MOD --> ACT
    ACT --> ENV
    ENV --> REW["External Task Reward"]
    REW --> UPD["Q-Table Update + Emotion Update"]
```

## Module Breakdown

1. **`src/environment/grid_world.py` (`GridWorld3D`)**:
   - Configurable 3D grid world (default `10 x 10 x 10`).
   - Generates reachable starts and goals via 3D BFS, static obstacles, dynamic moving obstacles, danger zones, and safe regions.
   - Enforces boundaries, collision resolution, mid-episode environmental shifts, and local hazard-sharing communication.

2. **`src/reinforcement/q_learning.py` (`QLearningPolicy`, `encode_observation_state`)**:
   - Compact 9-integer local state encoder shared identically by all agent types.
   - Tabular Q-Learning with epsilon-greedy action selection, optional additive action-bias modulation, terminal-state handling (no future bootstrapping), and JSON persistence.

3. **`src/emotions/occ_model.py` (`OCCEmotionModel`) & `src/emotions/emotion_blending.py` (`EmotionBlender`)**:
   - Deterministic OCC-inspired numerical appraisal for `fear`, `excitement`, `trust`, `frustration`, and `neutral` in `[0, 1]`.
   - Implements intensity decay, bounded event-driven growth, homeostatic regulation, transition logging, and single or normalized top-2 dual-emotion blending.

4. **`src/agents/` (`BaseAgent`, `RationalAgent`, `EmotionalAgent`)**:
   - `BaseAgent` tracks position, state, reward history, collisions, danger encounters, and cooperation counts.
   - `RationalAgent` uses pure `QLearningPolicy`.
   - `EmotionalAgent` layers `OCCEmotionModel` + `EmotionBlender` on top of `QLearningPolicy` and supports `set_modulation_enabled(False)` for exact rational equivalence.

5. **`src/simulation/swarm_simulator.py` (`SwarmSimulator`)**:
   - Coordinates multi-agent episodes in deterministic agent ID order, tracks per-step metrics, emotion intensity traces, and full 3D playback frames.

6. **`src/evaluation/metrics.py` & `src/visualization/`**:
   - Aggregates cross-seed metrics (mean and standard deviation), exports CSV/JSON reports, builds interactive Plotly 3D figures (`swarm_3d.py`), and generates Matplotlib PNG benchmark charts (`plots.py`).

7. **`app.py`, `train.py`, `evaluate.py`, `main.py`**:
   - CLI entry points for training/evaluation and an interactive 6-page Streamlit research dashboard.
