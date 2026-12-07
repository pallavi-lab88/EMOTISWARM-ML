# Reconstruction Assumptions — EMOTISWARM-ML

## Purpose of This Document
EMOTISWARM-ML is a ground-up reconstruction of an OCC-inspired emotion-driven multi-agent reinforcement learning study whose original source code and original research paper parameters were not present in the workspace. In accordance with scientific integrity principles, all reconstructed design choices, hyperparameters, and assumptions are documented explicitly below.

## Explicit Reconstruction Assumptions

1. **3D Grid Dimensions & Density**:
   - Reconstructed default grid size: `10 x 10 x 10` (`1,000` cells).
   - Quick Demo: `4` agents, `45` static obstacles, `4` dynamic obstacles, `25` danger zones, `10` safe regions, `max_steps = 80`.
   - Research Benchmark: `5` agents, `55` static obstacles, `6` dynamic obstacles, `35` danger zones, `12` safe regions, `max_steps = 100`.
   - Mid-episode environmental shift occurs at step `25` (Demo) / step `30` (Research), relocating 25% of danger zones to test post-shift adaptability.

2. **Reward Values**:
   - Goal reached: `+100.0`
   - Movement cost (including optional `STAY` action): `-1.0`
   - Invalid out-of-bounds movement: `-5.0`
   - Static/dynamic obstacle collision: `-10.0`
   - Agent-to-agent collision: `-10.0`
   - Danger-zone encounter: `-20.0`
   - Genuine successful cooperation: `+5.0` (capped once per unique `(sharer, receiver, hazard)` per episode).
   - Potential-based progress shaping (`progress_shaping_weight = 2.0`): applied identically to Rational, Single-Emotion, and Blended-Emotion groups during training so the rational baseline converges reliably in 150–400 episodes, while unshaped external task reward is strictly reported separately.

3. **OCC Emotion Parameters**:
   - `decay_rate` ($\lambda$) = `0.15`
   - `appraisal_gain` ($\eta$) = `0.65`
   - `regulation_threshold` ($\theta_{\text{reg}}$) = `0.85`, `regulation_factor` ($\rho$) = `0.80`
   - `modulation_scale` ($\kappa$) = `8.0`
   - `blending_min_threshold` ($\tau_{\min}$) = `0.15`
   - Emotion weights: `fear=1.0`, `excitement=0.8`, `trust=0.7`, `frustration=0.9`.

4. **Non-Equivalence Notice**:
   - Neither the exact equations, hyperparameters, nor the empirical numeric results are claimed to be identical to any external unpublished or unavailable original paper. All reported metrics come exclusively from executing this reconstructed codebase.
