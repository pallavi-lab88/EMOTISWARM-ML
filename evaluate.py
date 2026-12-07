"""Fair multi-seed evaluation pipeline for EMOTISWARM-ML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.emotions.emotion_blending import BLENDED_COMBINATIONS
from src.evaluation.metrics import (
    aggregate_episode_metrics,
    aggregate_seed_summaries,
    compute_intensity_over_time_df,
    save_evaluation_results,
)
from src.environment.grid_world import GridWorld3D
from src.simulation.swarm_simulator import (
    EpisodeSummary,
    SwarmSimulator,
    load_swarm_policies,
)
from src.utils.config_loader import load_config
from src.visualization.plots import generate_all_performance_figures


ALL_CATEGORIES: Tuple[str, ...] = ("rational", "single_emotion", "blended_emotion")


def evaluate_category_across_seeds(
    category: str,
    config: Dict[str, Any],
    model_path: Path,
    eval_seeds: List[int],
    num_episodes_per_seed: int,
    blended_pair: Optional[Tuple[str, str]] = None,
    modulation_enabled: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[EpisodeSummary]]:
    """Evaluate a frozen trained swarm across multiple independent evaluation seeds."""
    eval_epsilon = float(config["q_learning"].get("eval_epsilon", 0.02))
    seed_summaries: List[Dict[str, Any]] = []
    all_episodes: List[EpisodeSummary] = []

    for seed in eval_seeds:
        env = GridWorld3D.from_config(config, seed=seed)
        agents = load_swarm_policies(
            path=model_path,
            agent_category=category,
            config=config,
            agent_seed=seed * 100 + 13,
            blended_pair=blended_pair,
            modulation_enabled=modulation_enabled,
        )
        simulator = SwarmSimulator(env=env, agents=agents, agent_category=category)

        seed_episodes: List[EpisodeSummary] = []
        for ep in range(num_episodes_per_seed):
            ep_seed = seed * 10000 + ep
            summary = simulator.run_episode(
                episode_index=ep,
                env_seed=ep_seed,
                regenerate_env=True,
                learn=False,  # Freeze Q-tables during evaluation
                epsilon=eval_epsilon,
                record_trajectory=False,
                record_emotion_trace=True,
            )
            seed_episodes.append(summary)
            all_episodes.append(summary)

        seed_agg = aggregate_episode_metrics(seed_episodes)
        seed_agg["eval_seed"] = seed
        seed_summaries.append(seed_agg)

    cross_seed = aggregate_seed_summaries(seed_summaries)
    return cross_seed, seed_summaries, all_episodes


def run_evaluation_pipeline(
    config_path: str | Path = "config/demo.yaml",
    models_dir: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    figures_dir: Optional[str | Path] = None,
    eval_seeds_override: Optional[List[int]] = None,
    episodes_override: Optional[int] = None,
    generate_plots: bool = True,
    evaluate_blended_pairs: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run controlled evaluation across rational, single-emotion, and blended-emotion swarms."""
    config = load_config(config_path)
    exp_cfg = config["experiment"]
    mode = exp_cfg.get("mode", "demo")

    in_models = Path(models_dir) if models_dir else Path("models") / mode
    out_results = Path(results_dir) if results_dir else Path("results") / mode
    out_figures = Path(figures_dir) if figures_dir else Path("results") / "figures"
    out_results.mkdir(parents=True, exist_ok=True)

    eval_seeds = [int(s) for s in (eval_seeds_override or exp_cfg.get("eval_seeds", [101, 102, 103, 104, 105]))]
    num_episodes = int(episodes_override or exp_cfg.get("num_eval_episodes", 20))

    summary_rows: List[Dict[str, Any]] = []
    per_seed_all: List[Dict[str, Any]] = []
    all_episodes: List[EpisodeSummary] = []

    for category in ALL_CATEGORIES:
        model_path = in_models / f"{category}.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found: {model_path}. Run train.py first.")
        cross_seed, seed_rows, episodes = evaluate_category_across_seeds(
            category=category,
            config=config,
            model_path=model_path,
            eval_seeds=eval_seeds,
            num_episodes_per_seed=num_episodes,
        )
        summary_rows.append(cross_seed)
        per_seed_all.extend(seed_rows)
        all_episodes.extend(episodes)

        if verbose:
            print(
                f"  [{category}] Reward={cross_seed['avg_agent_external_reward_mean']:.2f} "
                f"± {cross_seed['avg_agent_external_reward_std']:.2f} | "
                f"GoalRate={cross_seed['goal_completion_rate_mean'] * 100:.1f}% | "
                f"ObsCol={cross_seed['obstacle_collisions_mean']:.2f} | "
                f"Danger={cross_seed['danger_encounters_mean']:.2f} | "
                f"Coop={cross_seed['cooperation_frequency_mean']:.2f}"
            )

    csv_path, json_path = save_evaluation_results(
        summary_rows=summary_rows,
        config=config,
        output_dir=out_results,
        prefix="comparison",
    )

    with (out_results / "per_seed_results.json").open("w", encoding="utf-8") as handle:
        json.dump(per_seed_all, handle, indent=2)

    # Optional blended-pair ablation
    blended_pair_results: List[Dict[str, Any]] = []
    if evaluate_blended_pairs:
        blended_model_path = in_models / "blended_emotion.json"
        for pair in BLENDED_COMBINATIONS:
            cross_seed, _, _ = evaluate_category_across_seeds(
                category="blended_emotion",
                config=config,
                model_path=blended_model_path,
                eval_seeds=eval_seeds,
                num_episodes_per_seed=num_episodes,
                blended_pair=pair,
            )
            cross_seed["blended_pair"] = f"{pair[0]}+{pair[1]}"
            blended_pair_results.append(cross_seed)
        with (out_results / "blended_pairs_results.json").open("w", encoding="utf-8") as handle:
            json.dump(blended_pair_results, handle, indent=2)

    generated_figures: List[str] = []
    if generate_plots:
        curve_csv = out_results / "learning_curves.csv"
        if curve_csv.exists():
            learning_df = pd.read_csv(curve_csv)
        else:
            learning_df = pd.DataFrame(
                columns=["episode", "agent_category", "mean_agent_external_reward"]
            )
        intensity_df = compute_intensity_over_time_df(all_episodes)
        figs = generate_all_performance_figures(
            learning_df=learning_df,
            summary_rows=summary_rows,
            intensity_df=intensity_df,
            output_dir=out_figures,
        )
        generated_figures = [str(p) for p in figs]

    return {
        "mode": mode,
        "summary_rows": summary_rows,
        "blended_pair_results": blended_pair_results,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "figures": generated_figures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained EMOTISWARM-ML agents fairly across seeds.")
    parser.add_argument("--config", type=str, default="config/demo.yaml", help="Path to YAML config file.")
    parser.add_argument("--models-dir", type=str, default=None, help="Directory containing trained models.")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory to write CSV/JSON results.")
    parser.add_argument("--figures-dir", type=str, default="results/figures", help="Directory to write PNG figures.")
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None, help="Override evaluation seeds.")
    parser.add_argument("--episodes", type=int, default=None, help="Override evaluation episodes per seed.")
    parser.add_argument("--no-plots", action="store_true", help="Disable PNG figure generation.")
    parser.add_argument(
        "--blended-pairs",
        action="store_true",
        help="Also evaluate each specific dual-emotion combination.",
    )
    args = parser.parse_args()

    result = run_evaluation_pipeline(
        config_path=args.config,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        eval_seeds_override=args.eval_seeds,
        episodes_override=args.episodes,
        generate_plots=not args.no_plots,
        evaluate_blended_pairs=args.blended_pairs,
        verbose=True,
    )
    print(f"Evaluation complete. Results written to {result['csv_path']} and {result['json_path']}")


if __name__ == "__main__":
    main()
