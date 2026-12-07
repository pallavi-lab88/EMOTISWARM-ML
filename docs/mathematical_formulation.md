# Mathematical Formulation — EMOTISWARM-ML

## 1. Compact State Space
Given agent position $p = (x, y, z)$ and assigned goal $g = (g_x, g_y, g_z)$ in a 3D grid of size $N_x \times N_y \times N_z$, the ego-centric state vector is:
$$s = (\delta_x, \delta_y, \delta_z, \sigma_x, \sigma_y, \sigma_z, b_{\text{danger}}, b_{\text{blocked}}, b_{\text{alert}})$$
where:
- $\delta_k = \text{sign}(g_k - p_k) \in \{-1, 0, 1\}$ for $k \in \{x, y, z\}$ (27 goal-direction combinations).
- $\sigma_k \in \{0:\text{Free}, 1:\text{Blocked}, 2:\text{Danger}\}$ is the cell status one step along axis $k$ in direction $\delta_k$ (0 if $\delta_k = 0$).
- $b_{\text{danger}}, b_{\text{blocked}}, b_{\text{alert}} \in \{0, 1\}$ indicate whether any adjacent 6-neighbor is a danger cell, any is blocked, or a cooperating neighbor alerted an adjacent hazard.

Theoretical maximum state count: $27 \times 3^3 \times 2^3 = 5{,}832$ states.

## 2. Tabular Q-Learning Update
For every transition $(s_t, a_t, r_t, s_{t+1}, \text{done}_t)$, both rational and emotional agents update Q-values using:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma (1 - \text{done}_t) \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$
where $\alpha \in (0, 1]$ is the learning rate, $\gamma \in [0, 1]$ is the discount factor, and terminal transitions ($\text{done}_t = 1$) do not bootstrap future rewards.

## 3. Reward Function
Total training reward combines unshaped external task reward $r^{\text{ext}}_t$ and optional potential-based progress shaping $r^{\text{shape}}_t$:
$$r^{\text{ext}}_t = c_{\text{move}} + r_{\text{goal}} \mathbb{I}[\text{goal}] + r_{\text{invalid}} \mathbb{I}[\text{oob}] + r_{\text{obs}} \mathbb{I}[\text{obs\_col}] + r_{\text{agt}} \mathbb{I}[\text{agt\_col}] + r_{\text{danger}} \mathbb{I}[\text{danger}] + r_{\text{coop}} n_{\text{coop}}$$
$$r^{\text{shape}}_t = w_{\text{shape}} \cdot \left( d_1(p_t, g) - d_1(p_{t+1}, g) \right)$$
where $d_1(p, g) = |x - g_x| + |y - g_y| + |z - g_z|$ is 3D Manhattan distance. All evaluation headline metrics report **$r^{\text{ext}}_t$ (unshaped external task reward)** separately.

## 4. OCC-Inspired Emotion Dynamics
For each active emotion $e \in \{\text{fear}, \text{excitement}, \text{trust}, \text{frustration}\}$, deterministic appraisal produces $A_e(t) \in [0, 1]$. Intensity $I_e(t) \in [0, 1]$ updates as:
$$I_e^{\text{raw}}(t) = (1 - \lambda) I_e(t-1) + \eta A_e(t) \left(1 - I_e(t-1)\right)$$
where $\lambda$ is `decay_rate` and $\eta$ is `appraisal_gain`. If $I_e^{\text{raw}}(t) > \theta_{\text{reg}}$, homeostatic regulation applies:
$$I_e(t) = \theta_{\text{reg}} + \rho \left(I_e^{\text{raw}}(t) - \theta_{\text{reg}}\right), \qquad I_e(t) \leftarrow \text{clip}(I_e(t), 0, 1)$$
Neutral intensity is $I_{\text{neutral}}(t) = 1 - \max_{e} I_e(t)$.

## 5. Emotion-Modulated Action Selection & Blending
During greedy exploitation (with probability $1 - \epsilon$), actions maximize:
$$a^* = \arg\max_{a \in \mathcal{A}} \left[ Q(s_t, a) + M(s_t, a) \right]$$
- **Rational / Neutral / Disabled**: $M(s_t, a) = 0$.
- **Single-Emotion**: Let $e^* = \arg\max_e I_e(t)$ (if $I_{e^*} \ge \tau_{\min}$):
  $$M_{\text{single}}(s_t, a) = \kappa \cdot w_{e^*} \cdot I_{e^*}(t) \cdot p_{e^*}(s_t, a)$$
- **Blended-Emotion**: Let $(e_1, e_2)$ be the top-2 active emotions exceeding $\tau_{\min}$, with normalized weights:
  $$\tilde{w}_1 = \frac{I_{e_1}}{I_{e_1} + I_{e_2}}, \qquad \tilde{w}_2 = \frac{I_{e_2}}{I_{e_1} + I_{e_2}}$$
  $$M_{\text{blend}}(s_t, a) = \kappa \left( \tilde{w}_1 w_{e_1} I_{e_1} p_{e_1}(s_t, a) + \tilde{w}_2 w_{e_2} I_{e_2} p_{e_2}(s_t, a) \right)$$
where $p_e(s_t, a) \in [-1, 1]$ is emotion $e$'s deterministic action-preference vector and $\kappa$ is `modulation_scale`.
