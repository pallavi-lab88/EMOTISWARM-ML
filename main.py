"""Main entry point for running end-to-end EMOTISWARM-ML training, evaluation, and plotting."""

from __future__ import annotations

import argparse

from evaluate import run_evaluation_pipeline
from train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EMOTISWARM-ML: Train, evaluate, and plot Rational vs Emotional 3D swarm agents."
    )
    parser.add_argument("--config", type=str, default="config/demo.yaml", help="YAML configuration file.")
    parser.add_argument("--episodes", type=int, default=None, help="Optional override for training episodes.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Optional override for eval episodes.")
    parser.add_argument("--blended-pairs", action="store_true", help="Evaluate all dual-emotion combinations.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots.")
    args = parser.parse_args()

    train_out = run_training_pipeline(
        config_path=args.config,
        episodes_override=args.episodes,
        verbose=True,
    )
    eval_out = run_evaluation_pipeline(
        config_path=args.config,
        models_dir=train_out["models_dir"],
        episodes_override=args.eval_episodes,
        generate_plots=not args.no_plots,
        evaluate_blended_pairs=args.blended_pairs,
        verbose=True,
    )
    print("\nSummary Table:")
    for row in eval_out["summary_rows"]:
        print(
            f"- {row['agent_category']:16s} | "
            f"ExtReward={row['avg_agent_external_reward_mean']:6.2f} | "
            f"GoalRate={row['goal_completion_rate_mean'] * 100:5.1f}% | "
            f"ObsCol={row['obstacle_collisions_mean']:4.2f} | "
            f"Danger={row['danger_encounters_mean']:4.2f} | "
            f"Coop={row['cooperation_frequency_mean']:4.2f}"
        )


if __name__ == "__main__":
    main()
