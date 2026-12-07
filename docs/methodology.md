# Experimental Methodology — EMOTISWARM-ML

## 1. Fair Comparison Protocol
To isolate the effect of OCC-inspired emotional modulation on swarm reinforcement learning, all agent categories (**Rational Q-Learning**, **Single-Emotion Q-Learning**, and **Blended-Emotion Q-Learning**) are trained and evaluated under strictly matched conditions:

- **Identical Environments**: Matched grid dimensions, starting positions, goal positions, static obstacle layouts, dynamic obstacle schedules, danger zones, and mid-episode environmental shifts via deterministic environment seeds.
- **Equivalent Observations**: All agents receive the exact same local observation dictionary (`GridWorld3D.get_observation`) and compact state encoding (`encode_observation_state`). Emotional agents receive no privileged global map knowledge.
- **Identical External Rewards & Training Budgets**: All groups share the same external reward values, optional potential-based progress shaping weight, learning rate ($\alpha$), discount factor ($\gamma$), and exploration schedule ($\epsilon$).
- **Separate RNG Streams**: Environment layout/dynamics randomness (`GridWorld3D.rng`) is strictly isolated from each agent's exploration RNG (`QLearningPolicy.rng`).
- **Frozen Evaluation**: During evaluation, `learn=False` freezes all Q-tables (including preventing lazy insertion of unseen states into `q_table`), and every category uses the exact same `eval_epsilon`.
- **Independent Seeds**: Evaluation seeds (`[101..105]` in Demo, `[1001..1005]` in Research) are completely disjoint from training seeds (`42`).

## 2. Multi-Agent Communication & Cooperation
- Agents within `communication_radius` (default Manhattan distance $\le 2$) exchange locally sensed hazard coordinates (danger zones and dynamic obstacles within `sensor_radius`) that the neighbor has not yet observed.
- **Genuine Cooperation Metric**: A cooperation event (`+5.0` external reward) is awarded at most once per unique `(sharer_id, receiver_id, hazard_cell)` tuple per episode, and only when the receiving agent actually navigates adjacent to the communicated hazard and safely avoids stepping into it without colliding. This prevents infinite reward farming by standing near neighbors.

## 3. Agent Update Order & Collision Resolution
- Within each environment tick (`SwarmSimulator.run_episode`), active agents select actions based on current observations, and `GridWorld3D.step_all` executes moves sequentially in deterministic agent ID order (`0, 1, ..., N-1`).
- Attempting to move out of bounds, into a static/dynamic obstacle, or into an active neighbor's cell leaves the agent in its previous valid cell and applies the corresponding collision penalty.
- Once an agent reaches its goal, `agent_done[aid]` becomes `True` so it no longer blocks passing agents.

## 4. Limitations
- **Tabular Generalization**: Ego-centric local state encoding keeps the Q-table compact (~5,832 theoretical states) but cannot distinguish long-range U-shaped dead ends beyond immediate neighbor status.
- **Sequential Update Asymmetry**: Lower-ID agents move slightly earlier within each discrete tick, though matched across all agent categories.
- **Heuristic Action Preferences**: Emotional action biases $p_e(s, a)$ encode domain-grounded behavioral tendencies (e.g., danger aversion for Fear, goal alignment for Excitement), which act as inductive priors alongside learned Q-values rather than replacing Q-Learning.
