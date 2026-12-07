# EMOTISWARM-ML

**Emotion-Driven Multi-Agent Reinforcement Learning for Adaptive Swarm Behavior**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Pytest-21%20Passed-brightgreen.svg)](tests/)
[![Framework](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly%203D-ff4b4b.svg)](app.py)

---

## Project Overview

**EMOTISWARM-ML** is a modular 3D multi-agent reinforcement learning simulation platform that investigates how computational emotions—modeled after the **Ortony, Clore, and Collins (OCC)** appraisal framework—influence autonomous swarm learning, obstacle/danger avoidance, cooperation, and adaptability in dynamic environments.

> **Reconstruction Notice:** This repository is a ground-up reconstruction of an academic research concept whose original source code and paper parameters were unavailable. All equations, configurations, and hyperparameters are documented transparently in [docs/reconstruction_assumptions.md](docs/reconstruction_assumptions.md), and all reported results are newly generated from executing this codebase.

---

## Problem Statement & Research Objectives

In multi-agent 3D navigation with static obstacles, moving hazards, and mid-episode environmental shifts, conventional tabular Q-Learning agents learn purely from scalar task rewards and can suffer high collision rates or slow adaptation before Q-values converge across sparse 3D spaces.

**Objectives:**
1. Build a reproducible `10 × 10 × 10` 3D multi-agent grid world with guaranteed reachable goals, dynamic obstacles, danger zones, and local hazard-sharing cooperation.
2. Implement a fair baseline **Rational Q-Learning** swarm and compare it against **Single-Emotion** and **Blended-Emotion** Q-Learning swarms under identical environments, observations, external rewards, and evaluation budgets.
3. Quantify unshaped external reward, goal completion rate, full-swarm success, collision frequency, danger encounters, genuine cooperation, and emotion intensity dynamics.
4. Provide an interactive **Streamlit + Plotly 3D** research dashboard for trajectory replay, side-by-side comparison, emotion monitoring, and live experiments.

---

## Key Features

- **Configurable 3D Grid World (`GridWorld3D`)**: 6 cardinal movements (`+X, -X, +Y, -Y, +Z, -Z`) plus optional `STAY`, 3D BFS reachability verification, dynamic obstacle movement, and mid-episode danger shifts.
- **Fair Tabular Q-Learning (`QLearningPolicy`)**: Shared compact 9-integer local state encoding (`5,832` theoretical states), no bootstrapping on terminal states, and strictly read-only frozen Q-tables during evaluation.
- **OCC Computational Emotion Engine (`OCCEmotionModel`)**: Deterministic `[0, 1]` intensities for **Fear**, **Excitement**, **Trust**, **Frustration**, and **Neutral** with event appraisal, exponential decay, homeostatic regulation, and transition tracking.
- **Dual-Emotion Blending (`EmotionBlender`)**: Combines top-2 active emotions with normalized intensity weights ($\tilde{w}_1 + \tilde{w}_2 = 1$) to resolve conflicting preferences consistently.
- **Non-Farmable Swarm Cooperation**: Agents within communication radius share novel hazard observations and receive a capped cooperation bonus only when a neighbor safely avoids the communicated hazard.
- **Interactive 3D Dashboard (`app.py`)**: Dark-themed Streamlit application with Plotly 3D playback, side-by-side comparison, live training, and CSV/JSON export.

---

## Technology Stack

- **Core**: Python, NumPy, Pandas, PyYAML
- **Visualization & UI**: Plotly (3D trajectory playback), Matplotlib (publication PNG figures), Streamlit
- **Testing & CI**: Pytest, Streamlit `AppTest`, GitHub Actions

---

## System Architecture

```mermaid
flowchart LR
    ENV["3D GridWorld Environment"] --> OBS["Local Agent Observation"]
    OBS --> MODE{"Agent Category"}
    MODE -->|"Rational"| QP["Tabular Q-Learning Policy"]
    MODE -->|"Single / Blended Emotion"| OCC["OCC Appraisal & Intensity Update"]
    OCC --> BLEND["Emotion Action Modulation M(s, a)"]
    BLEND --> EQP["Effective Policy: Q(s, a) + M(s, a)"]
    QP --> ACT["Action Selection"]
    EQP --> ACT
    ACT --> ENV
    ENV --> REW["External Task Reward"]
    REW --> UPD["Q-Table Update (No Terminal Bootstrap)"]
```

Detailed documentation:
- [docs/architecture.md](docs/architecture.md)
- [docs/methodology.md](docs/methodology.md)
- [docs/mathematical_formulation.md](docs/mathematical_formulation.md)
- [docs/reconstruction_assumptions.md](docs/reconstruction_assumptions.md)
- [docs/interview_guide.md](docs/interview_guide.md)

---

## Algorithm & Emotion Summary

### Q-Learning Update
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma (1 - \text{done}_t) \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

### OCC Emotion Intensity Update & Blending
$$I_e^{\text{raw}}(t) = (1 - \lambda) I_e(t-1) + \eta A_e(t)\left(1 - I_e(t-1)\right)$$
- **Fear**: Danger proximity, danger encounters, collisions → promotes safe free moves.
- **Excitement**: Goal progress, positive rewards → reinforces goal-aligned moves.
- **Trust**: Shared neighbor alerts, cooperation → acts on shared alerts and avoids neighbor collisions.
- **Frustration**: Collisions, blocked paths, stalled progress → discourages repeating failed moves.
- **Neutral**: Absence of strong emotion ($M(s, a) = 0$); disabling emotional modulation recovers exact rational behavior.
- **Blending**: Top-2 emotions above threshold `0.15` are weighted by $\tilde{w}_i = I_i / (I_1 + I_2)$.

### Reward Function (Matched Across All Categories)
| Event | Reward |
|---|---|
| Goal Reached | `+100.0` |
| Step Movement Cost | `-1.0` |
| Invalid Move (Out of Bounds) | `-5.0` |
| Static / Dynamic Obstacle Collision | `-10.0` |
| Agent-to-Agent Collision | `-10.0` |
| Danger-Zone Encounter | `-20.0` |
| Genuine Cooperation (capped per unique hazard alert) | `+5.0` |
| Training Progress Shaping (applied equally to all groups) | `2.0 * Δdistance` |

*Note: All headline evaluation rewards report **unshaped external task reward** separately.*

---

## Project Folder Structure

```text
EMOTISWARM-ML/
├── .github/workflows/tests.yml
├── .streamlit/config.toml
├── config/
│   ├── demo.yaml
│   └── research.yaml
├── docs/
│   ├── architecture.md
│   ├── interview_guide.md
│   ├── mathematical_formulation.md
│   ├── methodology.md
│   └── reconstruction_assumptions.md
├── models/
│   ├── demo/
│   └── research/
├── results/
│   ├── demo/
│   ├── research/
│   └── figures/
├── screenshots/
├── src/
│   ├── agents/
│   ├── emotions/
│   ├── environment/
│   ├── evaluation/
│   ├── reinforcement/
│   ├── simulation/
│   ├── utils/
│   └── visualization/
├── tests/
├── app.py
├── evaluate.py
├── main.py
├── requirements.txt
└── train.py
```

---

## Installation & Usage

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Quick Demo (Train + Evaluate + Figures)
```powershell
python main.py --config config/demo.yaml
```

### 3. Run Training & Evaluation Separately
```powershell
# Train on research benchmark (400 episodes)
python train.py --config config/research.yaml

# Evaluate across 5 independent unseen seeds (30 episodes each) + blended pairs + PNG figures
python evaluate.py --config config/research.yaml --blended-pairs
```

### 4. Launch Interactive Streamlit Dashboard
```powershell
streamlit run app.py
```

### 5. Run Automated Tests
```powershell
pytest -v
```

---

## Actual Experimental Results

### Research Benchmark (`config/research.yaml`)
*Configuration: `10 × 10 × 10` grid, `5` agents, `55` static obstacles, `6` dynamic obstacles, `35` danger zones, `400` training episodes (seed `42`), evaluated with frozen Q-tables across **5 unseen evaluation seeds (`1001–1005`) × 30 episodes** (`150` episodes per category), `eval_epsilon = 0.02`.*

| Agent Category | Mean Agent Ext. Reward (± SD) | Goal Completion Rate | Full Swarm Success | Obstacle Collisions | Agent Collisions | Danger Encounters | Cooperation Events | Avg. Steps (Success) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rational Q-Learning** | `9.10 ± 7.58` | `80.1% ± 3.3%` | `34.0%` | `9.90` | `0.12` | `2.05` | `0.26` | `16.78` |
| **Single-Emotion Q-Learning** | `64.15 ± 4.42` | `90.9% ± 2.6%` | `60.7%` | `0.40` | `0.12` | `0.61` | `0.21` | `12.91` |
| **Blended-Emotion Q-Learning** | `45.48 ± 10.70` | `86.5% ± 1.7%` | `47.3%` | `1.57` | `0.10` | `1.08` | `0.15` | `13.50` |

### Quick Demo Benchmark (`config/demo.yaml`)
*Configuration: `10 × 10 × 10` grid, `4` agents, `150` training episodes (seed `42`), evaluated across **5 unseen seeds (`101–105`) × 20 episodes** (`100` episodes per category).*

| Agent Category | Mean Agent Ext. Reward (± SD) | Goal Completion Rate | Full Swarm Success | Obstacle Collisions | Danger Encounters | Cooperation Events |
|---|---:|---:|---:|---:|---:|---:|
| **Rational Q-Learning** | `23.21 ± 19.84` | `78.0% ± 8.5%` | `36.0%` | `3.22` | `2.19` | `0.12` |
| **Single-Emotion Q-Learning** | `73.88 ± 3.52` | `92.8% ± 2.0%` | `73.0%` | `0.09` | `0.37` | `0.09` |
| **Blended-Emotion Q-Learning** | `63.04 ± 8.61` | `90.3% ± 2.2%` | `67.0%` | `0.88` | `0.96` | `0.07` |

### Key Empirical Observations
- Both emotional configurations substantially outperformed the rational baseline in goal completion, full-swarm success, obstacle avoidance, and danger avoidance under matched conditions.
- **Single-emotion vs. Blended-emotion**: Single-emotion Q-Learning outperformed blended-emotion in this setup (`90.9%` vs. `86.5%` goal rate; `0.40` vs. `1.57` obstacle collisions) because blending diluted pure goal/caution signals when Excitement and Frustration co-activated.
- **Cooperation**: Genuine hazard-avoidance cooperation occurred at similar low rates (`0.15–0.26` events/episode) across categories because sparse agent crossings limited overlapping sensor zones.

---

## Performance Graphs

| Learning Curves | Reward Comparison |
|---|---|
| ![Learning Curves](results/figures/01_learning_curves.png) | ![Reward Comparison](results/figures/02_cumulative_reward_comparison.png) |

| Goal Completion Rate | Collision Comparison |
|---|---|
| ![Goal Completion](results/figures/03_goal_completion_rate.png) | ![Collisions](results/figures/04_collision_comparison.png) |

| Danger Encounters | Successful Completion Steps |
|---|---|
| ![Danger Encounters](results/figures/05_danger_encounters.png) | ![Completion Steps](results/figures/06_completion_steps.png) |

| Cooperation Comparison | Emotion Distribution |
|---|---|
| ![Cooperation](results/figures/07_cooperation_comparison.png) | ![Emotion Distribution](results/figures/08_emotion_distribution.png) |

| Emotion Intensity Over Time | Single vs Blended Comparison |
|---|---|
| ![Emotion Intensity](results/figures/09_emotion_intensity_over_time.png) | ![Single vs Blended](results/figures/10_single_vs_blended_comparison.png) |

---

## Limitations & Future Scope

- **Tabular State Scope**: Local ego-centric encoding keeps memory compact (`<= 5,832` states) but does not encode global path memory for deep concave dead ends.
- **Heuristic Action Priors**: OCC emotion preferences act as structured priors alongside learned Q-values; future work could learn appraisal and modulation weights end-to-end with Deep Q-Networks (DQN) or PPO.
- **Browser Visual Inspection**: Automated Streamlit `AppTest` and HTTP health checks (`200 ok`) verified all dashboard pages and controls; manual browser visual inspection remains recommended when Chrome DevTools MCP is attached.

---

## Developer Information

- **Developer**: Pallavi B R
- **GitHub**: [pallavi-lab88](https://github.com/pallavi-lab88)
- **Repository**: `EMOTISWARM-ML`
