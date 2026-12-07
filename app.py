"""EMOTISWARM-ML Interactive Research Dashboard (Streamlit)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from evaluate import evaluate_category_across_seeds
from src.emotions.emotion_blending import BLENDED_COMBINATIONS
from src.emotions.occ_model import EMOTION_COLORS, EMOTION_NAMES
from src.environment.grid_world import GridWorld3D
from src.evaluation.metrics import compute_learning_curve_df
from src.simulation.swarm_simulator import (
    EpisodeSummary,
    SwarmSimulator,
    build_agent_swarm,
    load_swarm_policies,
)
from src.utils.config_loader import load_config
from src.visualization.swarm_3d import build_swarm_3d_figure
from train import train_category


st.set_page_config(
    page_title="EMOTISWARM-ML",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark research theme refinements
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #94A3B8;
        margin-bottom: 1.25rem;
    }
    .metric-note {
        font-size: 0.85rem;
        color: #94A3B8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


CATEGORY_DISPLAY = {
    "rational": "Rational Q-Learning",
    "single_emotion": "Single-Emotion Q-Learning",
    "blended_emotion": "Blended-Emotion Q-Learning",
}


def _load_saved_results(dataset: str) -> Optional[Dict[str, Any]]:
    path = Path("results") / dataset / "comparison_results.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_learning_curves(dataset: str) -> Optional[pd.DataFrame]:
    path = Path("results") / dataset / "learning_curves.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _run_live_episode(
    category: str,
    config: Dict[str, Any],
    seed: int,
    use_pretrained: bool = True,
    pretrained_mode: str = "research",
    blended_pair: Optional[Tuple[str, str]] = None,
) -> EpisodeSummary:
    """Run one real 3D episode and return its full EpisodeSummary with trajectory."""
    env = GridWorld3D.from_config(config, seed=seed)
    model_path = Path("models") / pretrained_mode / f"{category}.json"
    if not model_path.exists():
        model_path = Path("models") / "demo" / f"{category}.json"

    agents = None
    if use_pretrained and model_path.exists():
        try:
            loaded = load_swarm_policies(
                path=model_path,
                agent_category=category,
                config=config,
                agent_seed=seed * 100 + 5,
                blended_pair=blended_pair,
            )
            if len(loaded) == env.num_agents and loaded[0].policy.num_actions == env.num_actions:
                agents = loaded
        except Exception:
            agents = None

    if agents is None:
        agents = build_agent_swarm(
            agent_category=category,
            config=config,
            num_agents=env.num_agents,
            num_actions=env.num_actions,
            agent_seed=seed * 100 + 5,
            blended_pair=blended_pair,
        )

    sim = SwarmSimulator(env=env, agents=agents, agent_category=category)
    eval_eps = float(config.get("q_learning", {}).get("eval_epsilon", 0.02))
    return sim.run_episode(
        episode_index=0,
        env_seed=seed,
        regenerate_env=False,
        learn=False,
        epsilon=eval_eps if agents is not None else None,
        record_trajectory=True,
        record_emotion_trace=True,
    )


def render_header() -> None:
    st.markdown('<div class="main-header">EMOTISWARM-ML</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Emotion-Driven Multi-Agent Reinforcement Learning for Adaptive Swarm Behavior '
        '— OCC-Inspired Reconstructed Research System</div>',
        unsafe_allow_html=True,
    )


def page_overview() -> None:
    st.header("Dashboard Overview")
    st.write(
        "EMOTISWARM-ML investigates how computational emotions inspired by the **Ortony, Clore, and Collins (OCC)** "
        "model influence multi-agent tabular Q-Learning in a dynamic 3D environment. Rational agents use pure "
        "epsilon-greedy Q-Learning, while emotional agents apply a separate, bounded emotion-modulation term during "
        "action selection over identical observations, action spaces, and external task rewards."
    )

    col_intro1, col_intro2 = st.columns(2)
    with col_intro1:
        st.subheader("Research Objective")
        st.markdown(
            "- Compare **Rational**, **Single-Emotion**, and **Blended-Emotion** swarms under matched 3D conditions.\n"
            "- Measure unshaped external task reward, goal completion rate, collisions, danger avoidance, and genuine cooperation.\n"
            "- Maintain scientific transparency: emotions are deterministic numerical variables in $[0, 1]$, not sentience."
        )
    with col_intro2:
        st.subheader("Algorithm Pipelines")
        st.code(
            "Rational:  Env -> Observation -> Q-Policy -> Action -> Reward -> Q-Update\n"
            "Emotional: Env -> Observation -> OCC Appraisal -> Q + M(emotion) -> Action -> Reward -> Q-Update",
            language="text",
        )

    st.divider()
    available_datasets = [d for d in ("research", "demo") if (Path("results") / d / "comparison_results.json").exists()]
    if not available_datasets:
        st.warning("No saved evaluation results found yet. Run `python main.py` or use the Training & Experiments page.")
        return

    selected_dataset = st.selectbox("Select Saved Benchmark Dataset", available_datasets, index=0)
    payload = _load_saved_results(selected_dataset)
    if payload is None:
        st.info("Selected dataset could not be loaded.")
        return

    rows = payload["results"]
    st.subheader(f"Actual Experimental Results ({selected_dataset.capitalize()} Benchmark)")
    cols = st.columns(len(rows))
    for col, row in zip(cols, rows):
        with col:
            cat_label = CATEGORY_DISPLAY.get(row["agent_category"], row["agent_category"])
            st.markdown(f"**{cat_label}**")
            st.metric("Goal Completion Rate", f"{row['goal_completion_rate_mean'] * 100:.1f}%")
            st.metric("Mean Ext. Reward", f"{row['avg_agent_external_reward_mean']:.2f}")
            st.metric(
                "Collisions (Obs / Agt)",
                f"{row['obstacle_collisions_mean']:.2f} / {row['agent_collisions_mean']:.2f}",
            )
            st.metric("Danger Encounters", f"{row['danger_encounters_mean']:.2f}")

    df_summary = pd.DataFrame(rows)
    display_cols = [
        "agent_category",
        "num_seeds",
        "episodes_per_seed",
        "avg_agent_external_reward_mean",
        "avg_agent_external_reward_std",
        "goal_completion_rate_mean",
        "full_swarm_success_rate_mean",
        "obstacle_collisions_mean",
        "agent_collisions_mean",
        "danger_encounters_mean",
        "cooperation_frequency_mean",
        "successful_agent_steps_mean",
    ]
    available_cols = [c for c in display_cols if c in df_summary.columns]
    st.dataframe(df_summary[available_cols], width="stretch", hide_index=True)

    curves_df = _load_learning_curves(selected_dataset)
    if curves_df is not None and not curves_df.empty:
        st.subheader("Training Learning Curves (Actual Episodes)")
        fig = px.line(
            curves_df,
            x="episode",
            y="mean_agent_external_reward",
            color="agent_category",
            template="plotly_dark",
            labels={
                "episode": "Training Episode",
                "mean_agent_external_reward": "Mean External Reward per Agent",
                "agent_category": "Agent Category",
            },
        )
        st.plotly_chart(fig, width="stretch")

    fig_files = sorted(Path("results/figures").glob("*.png"))
    if fig_files:
        with st.expander("View Generated Performance Figures (PNG)", expanded=False):
            for idx in range(0, len(fig_files), 2):
                c1, c2 = st.columns(2)
                c1.image(str(fig_files[idx]), caption=fig_files[idx].name)
                if idx + 1 < len(fig_files):
                    c2.image(str(fig_files[idx + 1]), caption=fig_files[idx + 1].name)


def page_3d_simulation() -> None:
    st.header("3D Swarm Simulation")
    st.write("Interactive 3D playback of recorded multi-agent trajectories with OCC emotion states.")

    base_cfg = load_config("config/demo.yaml")

    with st.sidebar:
        st.subheader("3D Simulation Controls")
        category = st.selectbox(
            "Agent Category",
            options=["rational", "single_emotion", "blended_emotion"],
            format_func=lambda x: CATEGORY_DISPLAY.get(x, x),
            index=2,
        )
        blended_pair = None
        if category == "blended_emotion":
            pair_options = ["auto"] + [f"{a}+{b}" for a, b in BLENDED_COMBINATIONS]
            pair_choice = st.selectbox("Blended Emotion Pair", pair_options, index=0)
            if pair_choice != "auto":
                parts = pair_choice.split("+")
                blended_pair = (parts[0], parts[1])

        num_agents = st.slider("Number of Agents", min_value=2, max_value=8, value=4)
        grid_dim = st.slider("Grid Size (N x N x N)", min_value=6, max_value=14, value=10)
        num_static = st.slider("Static Obstacles", min_value=0, max_value=100, value=45)
        num_dynamic = st.slider("Dynamic Obstacles", min_value=0, max_value=15, value=4)
        num_danger = st.slider("Danger Zones", min_value=0, max_value=80, value=25)
        seed = st.number_input("Environment Seed", min_value=1, max_value=99999, value=101, step=1)
        use_pretrained = st.checkbox("Use Pretrained Q-Tables (if available)", value=True)

    sim_cfg = copy.deepcopy(base_cfg)
    sim_cfg["environment"]["grid_size"] = [grid_dim, grid_dim, grid_dim]
    sim_cfg["environment"]["num_agents"] = num_agents
    sim_cfg["environment"]["num_static_obstacles"] = num_static
    sim_cfg["environment"]["num_dynamic_obstacles"] = num_dynamic
    sim_cfg["environment"]["num_danger_zones"] = num_danger

    c_run, c_reset = st.columns([1, 1])
    run_clicked = c_run.button("Start / Replay Simulation", type="primary")
    reset_clicked = c_reset.button("Reset Simulation")

    if reset_clicked:
        st.session_state.pop("sim_3d_summary", None)
        st.session_state["sim_3d_frame"] = 0

    if run_clicked or "sim_3d_summary" not in st.session_state:
        summary = _run_live_episode(
            category=category,
            config=sim_cfg,
            seed=int(seed),
            use_pretrained=use_pretrained,
            blended_pair=blended_pair,
        )
        st.session_state["sim_3d_summary"] = summary
        st.session_state["sim_3d_frame"] = 0

    summary: EpisodeSummary = st.session_state["sim_3d_summary"]
    traj = summary.trajectory
    max_frame = max(0, len(traj) - 1)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Mean Ext. Reward", f"{summary.mean_agent_external_reward:.2f}")
    m2.metric("Goal Completion", f"{summary.goal_completion_rate * 100:.1f}%")
    m3.metric("Obstacle Collisions", str(summary.obstacle_collisions))
    m4.metric("Danger Encounters", str(summary.danger_encounters))
    m5.metric("Cooperation Events", str(summary.cooperation_events))

    frame_idx = st.slider(
        "Inspect Simulation Frame",
        min_value=0,
        max_value=max_frame,
        value=min(st.session_state.get("sim_3d_frame", 0), max_frame),
        key="sim_3d_frame_slider",
    )
    st.session_state["sim_3d_frame"] = frame_idx

    fig = build_swarm_3d_figure(
        trajectory=traj,
        frame_index=frame_idx,
        title=f"3D Swarm Trajectory ({CATEGORY_DISPLAY.get(summary.agent_category, summary.agent_category)})",
        include_animation_controls=True,
    )
    st.plotly_chart(fig, width="stretch")

    # Current frame agent status table
    current_frame = traj[frame_idx]
    agent_rows = []
    for aid, info in sorted(current_frame["agents"].items()):
        ints = info["intensities"]
        agent_rows.append(
            {
                "Agent": f"A{aid}",
                "Position": str(info["position"]),
                "Goal": str(current_frame["goals"][aid]),
                "Reached Goal": info["done"],
                "Dominant Emotion": info["dominant_emotion"].capitalize(),
                "Modulation": info["blend_label"],
                "Fear": round(ints["fear"], 2),
                "Excitement": round(ints["excitement"], 2),
                "Trust": round(ints["trust"], 2),
                "Frustration": round(ints["frustration"], 2),
                "Cum. Ext. Reward": round(info["cumulative_external_reward"], 2),
            }
        )
    st.subheader(f"Agent States at Step {current_frame['step']}")
    st.dataframe(pd.DataFrame(agent_rows), width="stretch", hide_index=True)


def page_comparison() -> None:
    st.header("Rational vs Emotional Comparison")
    st.write(
        "Side-by-side comparison on **identical 3D grid layouts, starting positions, goals, obstacles, and danger zones**."
    )

    c1, c2 = st.columns([1, 2])
    seed = c1.number_input("Matched Environment Seed", min_value=1, max_value=99999, value=101)
    use_pretrained = c2.checkbox("Use Pretrained Policies", value=True, key="cmp_pretrained")

    cfg = load_config("config/demo.yaml")
    if st.button("Run Matched Side-by-Side Comparison", type="primary") or "cmp_results" not in st.session_state:
        st.session_state["cmp_results"] = {
            cat: _run_live_episode(cat, cfg, seed=int(seed), use_pretrained=use_pretrained)
            for cat in ("rational", "single_emotion", "blended_emotion")
        }

    cmp_data: Dict[str, EpisodeSummary] = st.session_state["cmp_results"]
    cols = st.columns(3)
    for col, cat in zip(cols, ("rational", "single_emotion", "blended_emotion")):
        ep = cmp_data[cat]
        with col:
            st.subheader(CATEGORY_DISPLAY[cat])
            st.metric("Mean Ext. Reward", f"{ep.mean_agent_external_reward:.2f}")
            st.metric("Goal Completion", f"{ep.goal_completion_rate * 100:.1f}%")
            st.metric("Obstacle Collisions", str(ep.obstacle_collisions))
            st.metric("Danger Encounters", str(ep.danger_encounters))
            st.metric("Cooperation Events", str(ep.cooperation_events))
            fig = build_swarm_3d_figure(
                trajectory=ep.trajectory,
                frame_index=len(ep.trajectory) - 1,
                title=CATEGORY_DISPLAY[cat],
                include_animation_controls=False,
                height=430,
            )
            st.plotly_chart(fig, width="stretch")

    st.subheader("Saved Multi-Seed Benchmark Comparison")
    saved = _load_saved_results("research") or _load_saved_results("demo")
    if saved is not None:
        df_cmp = pd.DataFrame(saved["results"])
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Goal Completion (%)",
                x=[CATEGORY_DISPLAY.get(c, c) for c in df_cmp["agent_category"]],
                y=df_cmp["goal_completion_rate_mean"] * 100.0,
                marker_color="#22C55E",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Full Swarm Success (%)",
                x=[CATEGORY_DISPLAY.get(c, c) for c in df_cmp["agent_category"]],
                y=df_cmp["full_swarm_success_rate_mean"] * 100.0,
                marker_color="#38BDF8",
            )
        )
        fig_bar.update_layout(barmode="group", template="plotly_dark", title="Multi-Seed Completion Rates (%)")
        st.plotly_chart(fig_bar, width="stretch")


def page_emotion_monitoring() -> None:
    st.header("Emotion Monitoring")
    st.write("Inspect per-agent OCC emotional intensities, dominant states, blended modes, and transitions over time.")

    summary: Optional[EpisodeSummary] = st.session_state.get("sim_3d_summary")
    if summary is None or summary.agent_category == "rational":
        cfg = load_config("config/demo.yaml")
        mode_choice = st.selectbox("Monitor Configuration", ["blended_emotion", "single_emotion"])
        seed = st.number_input("Episode Seed", min_value=1, max_value=99999, value=101, key="emo_seed")
        if st.button("Generate Emotional Trace", type="primary") or "emo_monitor_ep" not in st.session_state:
            st.session_state["emo_monitor_ep"] = _run_live_episode(mode_choice, cfg, seed=int(seed), use_pretrained=True)
        summary = st.session_state["emo_monitor_ep"]
    else:
        st.info(f"Showing emotional trace from current 3D simulation ({CATEGORY_DISPLAY.get(summary.agent_category, summary.agent_category)}).")

    traces = summary.agent_emotion_traces
    if not traces:
        st.warning("No emotional trace recorded for this run.")
        return

    agent_ids = sorted(traces.keys())
    selected_agent = st.selectbox("Select Agent", agent_ids, format_func=lambda i: f"Agent {i}")
    agent_df = pd.DataFrame(traces[selected_agent])

    if agent_df.empty:
        st.info("Selected agent finished at step 0 or recorded no active steps.")
        return

    latest = agent_df.iloc[-1]
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, emo in zip((c1, c2, c3, c4, c5), EMOTION_NAMES):
        col.metric(emo.capitalize(), f"{latest[emo]:.2f}")

    st.caption(f"Final Dominant Emotion: **{latest['dominant_emotion'].upper()}** | Modulation Label: **{latest['blend_label']}**")

    fig = go.Figure()
    for emo in EMOTION_NAMES:
        fig.add_trace(
            go.Scatter(
                x=agent_df["step"],
                y=agent_df[emo],
                mode="lines+markers",
                name=emo.capitalize(),
                line=dict(color=EMOTION_COLORS[emo], width=2.2),
            )
        )
    fig.update_layout(
        title=f"Agent {selected_agent} Emotion Intensities Over Episode Steps",
        xaxis_title="Step",
        yaxis_title="Intensity [0, 1]",
        yaxis=dict(range=[0, 1.05]),
        template="plotly_dark",
    )
    st.plotly_chart(fig, width="stretch")

    # Show emotional transitions detected from dominant_emotion sequence
    transitions = []
    prev_dom = None
    for _, row in agent_df.iterrows():
        cur_dom = row["dominant_emotion"]
        if prev_dom is not None and cur_dom != prev_dom:
            transitions.append(
                {
                    "Step": int(row["step"]),
                    "From": prev_dom.capitalize(),
                    "To": cur_dom.capitalize(),
                    "Modulation": row["blend_label"],
                }
            )
        prev_dom = cur_dom

    st.subheader("Detected Emotional Transitions")
    if transitions:
        st.dataframe(pd.DataFrame(transitions), width="stretch", hide_index=True)
    else:
        st.write("No dominant emotion switches occurred during this agent's trajectory.")


def page_training_experiments() -> None:
    st.header("Training and Experiments")
    st.write("Run live tabular Q-Learning training and frozen multi-seed evaluation directly from the dashboard.")

    base_cfg = load_config("config/demo.yaml")
    c1, c2, c3, c4 = st.columns(4)
    episodes = c1.number_input("Training Episodes", min_value=10, max_value=300, value=40, step=10)
    num_agents = c2.number_input("Number of Agents", min_value=2, max_value=8, value=4, step=1)
    grid_dim = c3.number_input("Grid Size (N x N x N)", min_value=5, max_value=14, value=8, step=1)
    max_steps = c4.number_input("Max Steps / Episode", min_value=20, max_value=150, value=60, step=10)

    c5, c6, c7, c8 = st.columns(4)
    lr = c5.number_input("Learning Rate (alpha)", min_value=0.01, max_value=1.0, value=0.20, step=0.05)
    gamma = c6.number_input("Discount Factor (gamma)", min_value=0.10, max_value=0.99, value=0.95, step=0.05)
    eps_start = c7.number_input("Initial Epsilon", min_value=0.05, max_value=1.0, value=1.0, step=0.05)
    seed = c8.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1)

    if st.button("Run Real Training & Evaluation", type="primary"):
        custom_cfg = copy.deepcopy(base_cfg)
        custom_cfg["environment"]["grid_size"] = [int(grid_dim), int(grid_dim), int(grid_dim)]
        custom_cfg["environment"]["num_agents"] = int(num_agents)
        custom_cfg["environment"]["max_steps_per_episode"] = int(max_steps)
        custom_cfg["q_learning"]["learning_rate"] = float(lr)
        custom_cfg["q_learning"]["discount_factor"] = float(gamma)
        custom_cfg["q_learning"]["epsilon_start"] = float(eps_start)

        exp_dir = Path("results") / "interactive_run"
        model_dir = Path("models") / "interactive_run"
        exp_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        eval_seeds = [int(seed) + 1000, int(seed) + 1001, int(seed) + 1002]
        eval_rows = []
        curves = []

        with st.spinner("Training and evaluating Rational, Single-Emotion, and Blended-Emotion agents..."):
            for cat in ("rational", "single_emotion", "blended_emotion"):
                model_path = model_dir / f"{cat}.json"
                ep_sums, _ = train_category(
                    category=cat,
                    config=custom_cfg,
                    train_seed=int(seed),
                    num_episodes=int(episodes),
                    model_output_path=model_path,
                    verbose=False,
                )
                curves.append(compute_learning_curve_df(ep_sums))
                cross_seed, _, _ = evaluate_category_across_seeds(
                    category=cat,
                    config=custom_cfg,
                    model_path=model_path,
                    eval_seeds=eval_seeds,
                    num_episodes_per_seed=5,
                )
                eval_rows.append(cross_seed)

        curve_df = pd.concat(curves, ignore_index=True)
        st.session_state["interactive_curve_df"] = curve_df
        st.session_state["interactive_eval_rows"] = eval_rows

    if "interactive_eval_rows" in st.session_state:
        eval_df = pd.DataFrame(st.session_state["interactive_eval_rows"])
        curve_df = st.session_state["interactive_curve_df"]

        st.subheader("Interactive Evaluation Results (Frozen Q-Tables, 3 Eval Seeds)")
        st.dataframe(
            eval_df[
                [
                    "agent_category",
                    "avg_agent_external_reward_mean",
                    "goal_completion_rate_mean",
                    "obstacle_collisions_mean",
                    "danger_encounters_mean",
                    "cooperation_frequency_mean",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

        fig = px.line(
            curve_df,
            x="episode",
            y="mean_agent_external_reward",
            color="agent_category",
            template="plotly_dark",
            title="Live Training Learning Curve",
        )
        st.plotly_chart(fig, width="stretch")

        csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
        json_bytes = json.dumps(st.session_state["interactive_eval_rows"], indent=2).encode("utf-8")
        d1, d2 = st.columns(2)
        d1.download_button("Download Evaluation CSV", data=csv_bytes, file_name="emotiswarm_eval.csv", mime="text/csv")
        d2.download_button("Download Evaluation JSON", data=json_bytes, file_name="emotiswarm_eval.json", mime="application/json")


def page_methodology() -> None:
    st.header("Research Methodology")
    st.markdown(
        """
        ### 1. System Architecture
        - **Rational Agents:** `Environment -> Observation -> Q-Learning Policy -> Action -> Reward -> Q-Update`
        - **Emotional Agents:** `Environment -> Observation -> OCC Appraisal -> Emotion-Modulated Policy -> Action -> Reward -> Q-Update`

        ### 2. Tabular Q-Learning & State Representation
        Each agent updates its Q-table using the standard Bellman update on external task reward $r$ (with no bootstrapping on terminal states):
        $$Q(s, a) \\leftarrow Q(s, a) + \\alpha \\left[ r + \\gamma (1 - \\text{done}) \\max_{a'} Q(s', a') - Q(s, a) \\right]$$

        The compact local state tuple encodes:
        - Goal direction sign $(g_x, g_y, g_z) \\in \\{-1, 0, 1\\}^3$
        - Neighbor cell status along active goal axes $(s_x, s_y, s_z) \\in \\{0:\\text{Free}, 1:\\text{Blocked}, 2:\\text{Danger}\\}^3$
        - Binary indicators for adjacent danger, adjacent blocked cells, and neighbor-shared hazard alerts.

        ### 3. OCC-Inspired Emotion Model
        Four active emotions (`fear`, `excitement`, `trust`, `frustration`) and `neutral` are represented as deterministic continuous variables $I_e(t) \\in [0, 1]$ updated via decay, bounded appraisal, and homeostatic regulation:
        $$I_e^{\\text{raw}}(t) = (1 - \\lambda) I_e(t-1) + \\eta A_e(t)(1 - I_e(t-1))$$
        When emotional modulation is disabled or all intensities stay below threshold (`neutral`), modulation bias $M(s, a) = 0$ and behaviour matches rational Q-Learning.

        ### 4. Emotion Blending
        In blended mode, the top-2 active emotions $(e_1, e_2)$ exceeding threshold are combined with normalized weights $\\tilde{w}_1 = I_{e_1}/(I_{e_1}+I_{e_2})$ and $\\tilde{w}_2 = I_{e_2}/(I_{e_1}+I_{e_2})$:
        $$M_{\\text{blend}}(s, a) = \\kappa \\left( \\tilde{w}_1 w_{e_1} I_{e_1} p_{e_1}(s, a) + \\tilde{w}_2 w_{e_2} I_{e_2} p_{e_2}(s, a) \\right)$$

        ### 5. Reward Function & Reconstruction Disclaimer
        - Goal reached: `+100` | Movement cost: `-1` | Invalid move: `-5`
        - Obstacle / Agent collision: `-10` | Danger encounter: `-20` | Genuine cooperation: `+5` (capped per unique hazard alert)
        - Potential-based progress shaping (`progress_shaping_weight = 2.0`) is applied identically across all experimental groups during training; unshaped external task reward is always reported separately.
        - **Reconstruction Notice:** This software is an OCC-inspired reconstructed research implementation. Original paper parameters and results were unavailable and are not fabricated.
        """
    )


def main() -> None:
    render_header()
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "3D Swarm Simulation",
            "Rational vs Emotional Comparison",
            "Emotion Monitoring",
            "Training and Experiments",
            "Research Methodology",
        ],
    )

    if page == "Dashboard Overview":
        page_overview()
    elif page == "3D Swarm Simulation":
        page_3d_simulation()
    elif page == "Rational vs Emotional Comparison":
        page_comparison()
    elif page == "Emotion Monitoring":
        page_emotion_monitoring()
    elif page == "Training and Experiments":
        page_training_experiments()
    elif page == "Research Methodology":
        page_methodology()


if __name__ == "__main__":
    main()
