"""Publication-quality Matplotlib figures generated from actual experiment outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.emotions.occ_model import EMOTION_COLORS, EMOTION_NAMES


CATEGORY_LABELS: Dict[str, str] = {
    "rational": "Rational Q-Learning",
    "single_emotion": "Single-Emotion Q-Learning",
    "blended_emotion": "Blended-Emotion Q-Learning",
}

CATEGORY_COLORS: Dict[str, str] = {
    "rational": "#38BDF8",
    "single_emotion": "#FACC15",
    "blended_emotion": "#A855F7",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#E2E8F0",
            "axes.titlecolor": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F8FAFC",
            "grid.color": "#334155",
            "grid.alpha": 0.5,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": "#475569",
            "font.size": 10,
        }
    )


def _rolling(series: pd.Series, window: int = 10) -> pd.Series:
    w = min(window, max(1, len(series) // 5))
    return series.rolling(window=w, min_periods=1).mean()


def generate_all_performance_figures(
    learning_df: pd.DataFrame,
    summary_rows: List[Dict[str, Any]],
    intensity_df: pd.DataFrame,
    output_dir: str | Path,
) -> List[Path]:
    """Generate the 10 required performance PNG figures from actual simulation data."""
    _apply_style()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    categories = [r["agent_category"] for r in summary_rows]
    labels = [CATEGORY_LABELS.get(c, c) for c in categories]
    colors = [CATEGORY_COLORS.get(c, "#94A3B8") for c in categories]
    x_pos = np.arange(len(categories))

    # 1. Learning curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for cat in categories:
        sub = learning_df[learning_df["agent_category"] == cat].sort_values("episode")
        if not sub.empty:
            grouped = sub.groupby("episode")["mean_agent_external_reward"]
            mean_curve = grouped.mean()
            smoothed = _rolling(mean_curve, window=15)
            ax.plot(
                smoothed.index,
                smoothed.values,
                label=CATEGORY_LABELS.get(cat, cat),
                color=CATEGORY_COLORS.get(cat, "#94A3B8"),
                linewidth=2.2,
            )
    ax.set_title("Training Learning Curves: Mean Agent External Reward")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Mean External Reward per Agent (Moving Avg)")
    ax.grid(True)
    ax.legend()
    p1 = out_dir / "01_learning_curves.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Cumulative reward comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [r["avg_agent_external_reward_mean"] for r in summary_rows]
    stds = [r["avg_agent_external_reward_std"] for r in summary_rows]
    bars = ax.bar(x_pos, means, yerr=stds, capsize=6, color=colors, edgecolor="#F8FAFC", linewidth=0.8)
    ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1)
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_title("Evaluation Mean Cumulative External Reward per Agent")
    ax.set_ylabel("External Reward (Mean ± SD)")
    ax.grid(True, axis="y")
    for bar, m in zip(bars, means):
        offset = 2.0 if m >= 0 else -5.0
        ax.text(bar.get_x() + bar.get_width() / 2, m + offset, f"{m:.1f}", ha="center", va="bottom", fontsize=9)
    p2 = out_dir / "02_cumulative_reward_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Goal completion rate comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    width = 0.35
    goal_rates = [r["goal_completion_rate_mean"] * 100.0 for r in summary_rows]
    full_rates = [r["full_swarm_success_rate_mean"] * 100.0 for r in summary_rows]
    b1 = ax.bar(x_pos - width / 2, goal_rates, width, label="Agent Goal Completion (%)", color="#22C55E")
    b2 = ax.bar(x_pos + width / 2, full_rates, width, label="Full Swarm Success (%)", color="#3B82F6")
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_ylim(0, 112)
    ax.set_title("Goal Completion Rate vs Full Swarm Success Rate")
    ax.set_ylabel("Completion Rate (%)")
    ax.grid(True, axis="y")
    ax.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    p3 = out_dir / "03_goal_completion_rate.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    # 4. Collision count comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    obs_m = [r["obstacle_collisions_mean"] for r in summary_rows]
    obs_s = [r["obstacle_collisions_std"] for r in summary_rows]
    agt_m = [r["agent_collisions_mean"] for r in summary_rows]
    agt_s = [r["agent_collisions_std"] for r in summary_rows]
    b1 = ax.bar(x_pos - width / 2, obs_m, width, yerr=obs_s, capsize=4, label="Obstacle Collisions", color="#F97316")
    b2 = ax.bar(x_pos + width / 2, agt_m, width, yerr=agt_s, capsize=4, label="Agent Collisions", color="#EC4899")
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_title("Average Collisions per Episode (Mean ± SD)")
    ax.set_ylabel("Collisions per Episode")
    ax.grid(True, axis="y")
    ax.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    p4 = out_dir / "04_collision_comparison.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p4)

    # 5. Danger encounter comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    dng_m = [r["danger_encounters_mean"] for r in summary_rows]
    dng_s = [r["danger_encounters_std"] for r in summary_rows]
    bars = ax.bar(x_pos, dng_m, yerr=dng_s, capsize=5, color="#EF4444", edgecolor="#F8FAFC")
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_title("Average Danger-Zone Encounters per Episode")
    ax.set_ylabel("Danger Encounters per Episode (Mean ± SD)")
    ax.grid(True, axis="y")
    for b, h in zip(bars, dng_m):
        ax.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    p5 = out_dir / "05_danger_encounters.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p5)

    # 6. Average completion steps (successful agent completions only)
    fig, ax = plt.subplots(figsize=(8, 5))
    step_m = [r["successful_agent_steps_mean"] or 0.0 for r in summary_rows]
    step_s = [r["successful_agent_steps_std"] or 0.0 for r in summary_rows]
    bars = ax.bar(x_pos, step_m, yerr=step_s, capsize=5, color=colors, edgecolor="#F8FAFC")
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_title("Average Steps to Successful Goal Completion (Successful Agents Only)")
    ax.set_ylabel("Steps (Mean ± SD)")
    ax.grid(True, axis="y")
    for b, r in zip(bars, summary_rows):
        val = r["successful_agent_steps_mean"]
        txt = f"{val:.1f}" if val is not None else "N/A"
        ax.text(b.get_x() + b.get_width() / 2, (val or 0.0) + 0.5, txt, ha="center", va="bottom", fontsize=9)
    p6 = out_dir / "06_completion_steps.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p6)

    # 7. Cooperation comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    coop_m = [r["cooperation_frequency_mean"] for r in summary_rows]
    comm_m = [r["communication_events_mean"] for r in summary_rows]
    b1 = ax.bar(x_pos - width / 2, coop_m, width, label="Genuine Cooperation Events", color="#10B981")
    b2 = ax.bar(x_pos + width / 2, comm_m, width, label="Hazard Alerts Shared", color="#06B6D4")
    ax.set_xticks(x_pos, labels, rotation=10)
    ax.set_title("Swarm Cooperation and Hazard Communication per Episode")
    ax.set_ylabel("Events per Episode")
    ax.grid(True, axis="y")
    ax.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    p7 = out_dir / "07_cooperation_comparison.png"
    fig.savefig(p7, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p7)

    # 8. Emotion distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    emo_rows = [r for r in summary_rows if r["agent_category"] != "rational"]
    if not emo_rows:
        emo_rows = summary_rows
    emo_x = np.arange(len(emo_rows))
    bottom = np.zeros(len(emo_rows))
    for emo_name in EMOTION_NAMES:
        vals = np.array([r["emotion_distribution"].get(emo_name, 0.0) * 100.0 for r in emo_rows])
        ax.bar(
            emo_x,
            vals,
            bottom=bottom,
            label=emo_name.capitalize(),
            color=EMOTION_COLORS[emo_name],
            width=0.5,
        )
        bottom += vals
    ax.set_xticks(emo_x, [CATEGORY_LABELS.get(r["agent_category"], r["agent_category"]) for r in emo_rows])
    ax.set_ylim(0, 105)
    ax.set_title("Dominant Emotion Distribution Across Active Evaluation Steps")
    ax.set_ylabel("Percentage of Steps (%)")
    ax.grid(True, axis="y")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    p8 = out_dir / "08_emotion_distribution.png"
    fig.savefig(p8, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p8)

    # 9. Emotion intensity over time
    fig, ax = plt.subplots(figsize=(9, 5))
    target_df = intensity_df[intensity_df["agent_category"] == "blended_emotion"]
    if target_df.empty:
        target_df = intensity_df[intensity_df["agent_category"] == "single_emotion"]
    if not target_df.empty:
        target_df = target_df.sort_values("step")
        for emo_name in EMOTION_NAMES:
            ax.plot(
                target_df["step"],
                target_df[emo_name],
                label=emo_name.capitalize(),
                color=EMOTION_COLORS[emo_name],
                linewidth=2.0,
            )
    ax.set_title("Mean OCC Emotion Intensities Over Episode Steps")
    ax.set_xlabel("Episode Step")
    ax.set_ylabel("Emotion Intensity [0, 1]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True)
    ax.legend()
    p9 = out_dir / "09_emotion_intensity_over_time.png"
    fig.savefig(p9, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p9)

    # 10. Single-emotion vs blended-emotion comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    sb_rows = [r for r in summary_rows if r["agent_category"] in ("single_emotion", "blended_emotion")]
    if not sb_rows:
        sb_rows = summary_rows
    metric_specs = [
        ("Goal Rate (%)", lambda r: r["goal_completion_rate_mean"] * 100.0),
        ("Full Swarm (%)", lambda r: r["full_swarm_success_rate_mean"] * 100.0),
        ("Obs. Collisions x10", lambda r: r["obstacle_collisions_mean"] * 10.0),
        ("Danger Enc. x10", lambda r: r["danger_encounters_mean"] * 10.0),
        ("Cooperation x10", lambda r: r["cooperation_frequency_mean"] * 10.0),
    ]
    mx = np.arange(len(metric_specs))
    bar_w = 0.35
    for idx, row in enumerate(sb_rows):
        vals = [fn(row) for _, fn in metric_specs]
        offset = (idx - (len(sb_rows) - 1) / 2.0) * bar_w
        bars = ax.bar(
            mx + offset,
            vals,
            bar_w,
            label=CATEGORY_LABELS.get(row["agent_category"], row["agent_category"]),
            color=CATEGORY_COLORS.get(row["agent_category"], "#94A3B8"),
        )
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(mx, [name for name, _ in metric_specs], rotation=12)
    ax.set_title("Single-Emotion vs Blended-Emotion Performance Profile")
    ax.set_ylabel("Metric Value (Scaled Where Noted)")
    ax.grid(True, axis="y")
    ax.legend()
    p10 = out_dir / "10_single_vs_blended_comparison.png"
    fig.savefig(p10, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p10)

    return generated
