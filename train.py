"""Training pipeline CLI for EMOTISWARM-ML."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.evaluation.metrics import aggregate_episode_metrics, compute_learning_curve_df
from src.environment.grid_world import GridWorld3D
from src.simulation.swarm_simulator import (
    EpisodeSummary,
    SwarmSimulator,
    build_agent_swarm,
    save_swarm_policies,
)
from src.utils.config_loader import load_config


ALL_CATEGORIES: Tuple[str, ...] = ("rational", "single_emotion", "blended_emotion")


def train_category(
    category: str,
    config: Dict[str, Any],
    train_seed: int,
    num_episodes: int,
    model_output_path: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[List[EpisodeSummary], Dict[str, Any]]:
    """Train one agent swarm category over matched seeded environments."""
    env = GridWorld3D.from_config(config, seed=train_seed)
    agents = build_agent_swarm(
        agent_category=category,
        config=config,
        num_agents=env.num_agents,
        num_actions=env.num_actions,
        agent_seed=train_seed * 100 + 7,
    )
    simulator = SwarmSimulator(env=env, agents=agents, agent_category=category)

    summaries: List[EpisodeSummary] = []
    start_time = time.perf_counter()

    for ep in range(num_episodes):
        ep_env_seed = train_seed * 10000 + ep
        summary = simulator.run_episode(
            episode_index=ep,
            env_seed=ep_env_seed,
            regenerate_env=True,
            learn=True,
            record_trajectory=False,
            record_emotion_trace=False,
        )
        summaries.append(summary)

        if verbose and ((ep + 1) % max(1, num_episodes // 5) == 0 or ep == num_episodes - 1):
            print(
                f"  [{category}] Episode {ep + 1}/{num_episodes} | "
                f"MeanExtReward={summary.mean_agent_external_reward:.2f} | "
                f"GoalRate={summary.goal_completion_rate * 100:.1f}% | "
                f"Eps={agents[0].policy.epsilon:.3f}"
            )

    elapsed = time.perf_counter() - start_time
    if model_output_path is not None:
        save_swarm_policies(
            agents,
            model_output_path,
            metadata={
                "category": category,
                "train_seed": train_seed,
                "num_episodes": num_episodes,
                "elapsed_seconds": round(elapsed, 3),
            },
        )

    agg = aggregate_episode_metrics(summaries)
    agg["train_seed"] = train_seed
    agg["elapsed_seconds"] = round(elapsed, 3)
    return summaries, agg


def run_training_pipeline(
    config_path: str | Path = "config/demo.yaml",
    categories: Tuple[str, ...] = ALL_CATEGORIES,
    episodes_override: Optional[int] = None,
    seed_override: Optional[int] = None,
    models_dir: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run full training across selected agent categories and save models and learning curves."""
    config = load_config(config_path)
    exp_cfg = config["experiment"]
    mode = exp_cfg.get("mode", "demo")
    num_episodes = int(episodes_override or exp_cfg["num_train_episodes"])
    train_seed = int(seed_override if seed_override is not None else exp_cfg.get("train_seed", 42))

    out_models = Path(models_dir) if models_dir else Path("models") / mode
    out_results = Path(results_dir) if results_dir else Path("results") / mode
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)

    all_curves: List[pd.DataFrame] = []
    train_summaries: List[Dict[str, Any]] = []

    if verbose:
        print(f"Starting EMOTISWARM-ML training ({mode}) | episodes={num_episodes} | seed={train_seed}")

    for category in categories:
        model_path = out_models / f"{category}.json"
        ep_summaries, agg = train_category(
            category=category,
            config=config,
            train_seed=train_seed,
            num_episodes=num_episodes,
            model_output_path=model_path,
            verbose=verbose,
        )
        curve_df = compute_learning_curve_df(ep_summaries)
        curve_df["train_seed"] = train_seed
        all_curves.append(curve_df)
        train_summaries.append(agg)

    combined_curve = pd.concat(all_curves, ignore_index=True)
    curve_csv = out_results / "learning_curves.csv"
    combined_curve.to_csv(curve_csv, index=False)

    return {
        "mode": mode,
        "models_dir": str(out_models),
        "learning_curves_csv": str(curve_csv),
        "summaries": train_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EMOTISWARM-ML multi-agent RL models.")
    parser.add_argument("--config", type=str, default="config/demo.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(ALL_CATEGORIES),
        choices=list(ALL_CATEGORIES),
        help="Agent categories to train.",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override training episodes.")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed.")
    parser.add_argument("--models-dir", type=str, default=None, help="Directory to save trained models.")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory to save learning curves.")
    args = parser.parse_args()

    result = run_training_pipeline(
        config_path=args.config,
        categories=tuple(args.categories),
        episodes_override=args.episodes,
        seed_override=args.seed,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        verbose=True,
    )
    print(f"Training complete. Models saved to {result['models_dir']}")


if __name__ == "__main__":
    main()
