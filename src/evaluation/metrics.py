"""Scientific evaluation metrics, aggregation, and CSV/JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.emotions.occ_model import EMOTION_NAMES
from src.simulation.swarm_simulator import EpisodeSummary


def _mean_std(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def aggregate_episode_metrics(episodes: List[EpisodeSummary]) -> Dict[str, Any]:
    """Compute aggregate metrics across a list of EpisodeSummary objects."""
    if not episodes:
        raise ValueError("Cannot aggregate an empty list of episodes")

    category = episodes[0].agent_category
    mean_rewards = [ep.mean_agent_external_reward for ep in episodes]
    total_rewards = [ep.total_external_reward for ep in episodes]
    goal_rates = [ep.goal_completion_rate for ep in episodes]
    full_successes = [1.0 if ep.full_swarm_success else 0.0 for ep in episodes]
    obs_cols = [float(ep.obstacle_collisions) for ep in episodes]
    agt_cols = [float(ep.agent_collisions) for ep in episodes]
    dangers = [float(ep.danger_encounters) for ep in episodes]
    coops = [float(ep.cooperation_events) for ep in episodes]
    comms = [float(ep.communication_events) for ep in episodes]

    # Distinguish successful completions vs unsuccessful episodes
    successful_agent_steps = [float(s) for ep in episodes for s in ep.successful_agent_steps]
    successful_swarm_steps = [
        float(ep.swarm_completion_steps)
        for ep in episodes
        if ep.swarm_completion_steps is not None
    ]

    # Adaptability after mid-episode environmental shift
    total_post_danger = sum(ep.post_shift_danger_encounters for ep in episodes)
    total_post_steps = sum(ep.post_shift_steps for ep in episodes)
    post_shift_danger_rate = (
        float(total_post_danger) / float(total_post_steps) if total_post_steps > 0 else 0.0
    )

    # Learning efficiency indicators (applicable on ordered training curves)
    n = len(episodes)
    q_slice = max(1, n // 4)
    initial_reward_mean = float(np.mean(mean_rewards[:q_slice]))
    final_reward_mean = float(np.mean(mean_rewards[-q_slice:]))
    final_goal_rate_mean = float(np.mean(goal_rates[-q_slice:]))

    # Emotion distribution across all active agent-steps
    total_emo_counts = {name: 0 for name in EMOTION_NAMES}
    for ep in episodes:
        for name in EMOTION_NAMES:
            total_emo_counts[name] += ep.emotion_counts.get(name, 0)
    total_emo_steps = max(1, sum(total_emo_counts.values()))
    emotion_distribution = {
        name: float(total_emo_counts[name]) / float(total_emo_steps)
        for name in EMOTION_NAMES
    }

    reward_mean, reward_std = _mean_std(mean_rewards)
    total_reward_mean, total_reward_std = _mean_std(total_rewards)
    goal_mean, goal_std = _mean_std(goal_rates)
    full_mean, full_std = _mean_std(full_successes)
    obs_mean, obs_std = _mean_std(obs_cols)
    agt_mean, agt_std = _mean_std(agt_cols)
    danger_mean, danger_std = _mean_std(dangers)
    coop_mean, coop_std = _mean_std(coops)
    comm_mean, comm_std = _mean_std(comms)
    agent_steps_mean, agent_steps_std = _mean_std(successful_agent_steps)
    swarm_steps_mean, swarm_steps_std = _mean_std(successful_swarm_steps)

    return {
        "agent_category": category,
        "num_episodes": len(episodes),
        "avg_agent_external_reward_mean": reward_mean,
        "avg_agent_external_reward_std": reward_std,
        "swarm_total_external_reward_mean": total_reward_mean,
        "swarm_total_external_reward_std": total_reward_std,
        "goal_completion_rate_mean": goal_mean,
        "goal_completion_rate_std": goal_std,
        "full_swarm_success_rate_mean": full_mean,
        "full_swarm_success_rate_std": full_std,
        "obstacle_collisions_mean": obs_mean,
        "obstacle_collisions_std": obs_std,
        "agent_collisions_mean": agt_mean,
        "agent_collisions_std": agt_std,
        "danger_encounters_mean": danger_mean,
        "danger_encounters_std": danger_std,
        "cooperation_frequency_mean": coop_mean,
        "cooperation_frequency_std": coop_std,
        "communication_events_mean": comm_mean,
        "communication_events_std": comm_std,
        "successful_agent_steps_mean": agent_steps_mean if successful_agent_steps else None,
        "successful_agent_steps_std": agent_steps_std if successful_agent_steps else None,
        "successful_agent_count": len(successful_agent_steps),
        "successful_swarm_steps_mean": swarm_steps_mean if successful_swarm_steps else None,
        "successful_swarm_steps_std": swarm_steps_std if successful_swarm_steps else None,
        "successful_swarm_count": len(successful_swarm_steps),
        "post_shift_danger_rate": post_shift_danger_rate,
        "learning_reward_gain": final_reward_mean - initial_reward_mean,
        "final_quarter_goal_rate": final_goal_rate_mean,
        "emotion_distribution": emotion_distribution,
    }


def aggregate_seed_summaries(seed_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-seed evaluation summaries into cross-seed mean and standard deviation."""
    if not seed_summaries:
        raise ValueError("seed_summaries must not be empty")

    category = seed_summaries[0]["agent_category"]
    scalar_keys = [
        "avg_agent_external_reward_mean",
        "swarm_total_external_reward_mean",
        "goal_completion_rate_mean",
        "full_swarm_success_rate_mean",
        "obstacle_collisions_mean",
        "agent_collisions_mean",
        "danger_encounters_mean",
        "cooperation_frequency_mean",
        "communication_events_mean",
        "post_shift_danger_rate",
    ]

    aggregated: Dict[str, Any] = {
        "agent_category": category,
        "num_seeds": len(seed_summaries),
        "episodes_per_seed": seed_summaries[0]["num_episodes"],
    }

    for key in scalar_keys:
        vals = [float(s[key]) for s in seed_summaries]
        mean, std = _mean_std(vals)
        base = key[:-5] if key.endswith("_mean") else key
        aggregated[f"{base}_mean"] = mean
        aggregated[f"{base}_std"] = std

    # Handle nullable completion-step metrics cleanly
    for step_key in ("successful_agent_steps_mean", "successful_swarm_steps_mean"):
        valid = [float(s[step_key]) for s in seed_summaries if s.get(step_key) is not None]
        base = step_key[:-5]
        if valid:
            m, st = _mean_std(valid)
            aggregated[f"{base}_mean"] = m
            aggregated[f"{base}_std"] = st
        else:
            aggregated[f"{base}_mean"] = None
            aggregated[f"{base}_std"] = None

    emo_dist: Dict[str, float] = {}
    for name in EMOTION_NAMES:
        emo_dist[name] = float(
            np.mean([s["emotion_distribution"].get(name, 0.0) for s in seed_summaries])
        )
    aggregated["emotion_distribution"] = emo_dist
    return aggregated


def compute_learning_curve_df(episodes: List[EpisodeSummary]) -> pd.DataFrame:
    """Convert ordered training EpisodeSummary records into a tidy pandas DataFrame."""
    rows: List[Dict[str, Any]] = []
    for ep in episodes:
        rows.append(
            {
                "episode": ep.episode_index,
                "agent_category": ep.agent_category,
                "mean_agent_external_reward": ep.mean_agent_external_reward,
                "total_external_reward": ep.total_external_reward,
                "goal_completion_rate": ep.goal_completion_rate,
                "full_swarm_success": int(ep.full_swarm_success),
                "obstacle_collisions": ep.obstacle_collisions,
                "agent_collisions": ep.agent_collisions,
                "danger_encounters": ep.danger_encounters,
                "cooperation_events": ep.cooperation_events,
                "total_steps": ep.total_steps,
            }
        )
    return pd.DataFrame(rows)


def compute_intensity_over_time_df(episodes: List[EpisodeSummary]) -> pd.DataFrame:
    """Average step-by-step emotion intensities across episodes for visualization."""
    rows: List[Dict[str, Any]] = []
    for ep in episodes:
        for item in ep.emotion_intensity_series:
            rows.append(
                {
                    "agent_category": ep.agent_category,
                    "episode": ep.episode_index,
                    **item,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["agent_category", "step", *EMOTION_NAMES])
    df = pd.DataFrame(rows)
    grouped = df.groupby(["agent_category", "step"], as_index=False)[list(EMOTION_NAMES)].mean()
    return grouped


def save_evaluation_results(
    summary_rows: List[Dict[str, Any]],
    config: Dict[str, Any],
    output_dir: str | Path,
    prefix: str = "comparison",
) -> Tuple[Path, Path]:
    """Save structured comparison metrics to JSON and CSV files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{prefix}_results.json"
    csv_path = out / f"{prefix}_results.csv"

    payload = {
        "configuration": config,
        "results": summary_rows,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    flat_rows: List[Dict[str, Any]] = []
    for row in summary_rows:
        flat = {k: v for k, v in row.items() if k != "emotion_distribution"}
        for emo_name, emo_val in row.get("emotion_distribution", {}).items():
            flat[f"emotion_pct_{emo_name}"] = round(emo_val * 100.0, 2)
        flat_rows.append(flat)

    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
    return csv_path, json_path
