"""Configuration loading and validation utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment": {
        "name": "default",
        "mode": "demo",
        "train_seed": 42,
        "train_seeds": [42],
        "eval_seeds": [101, 102, 103, 104, 105],
        "num_train_episodes": 150,
        "num_eval_episodes": 20,
    },
    "environment": {
        "grid_size": [10, 10, 10],
        "num_agents": 4,
        "num_static_obstacles": 45,
        "num_dynamic_obstacles": 4,
        "num_danger_zones": 25,
        "num_safe_regions": 10,
        "dynamic_update_interval": 5,
        "env_shift_step": 25,
        "max_steps_per_episode": 80,
        "allow_stay_action": True,
        "communication_radius": 2,
        "sensor_radius": 2,
    },
    "rewards": {
        "goal_reached": 100.0,
        "movement_cost": -1.0,
        "invalid_movement": -5.0,
        "obstacle_collision": -10.0,
        "agent_collision": -10.0,
        "danger_encounter": -20.0,
        "cooperation_bonus": 5.0,
        "progress_shaping_weight": 0.0,
    },
    "q_learning": {
        "learning_rate": 0.15,
        "discount_factor": 0.95,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.985,
        "eval_epsilon": 0.02,
    },
    "emotions": {
        "decay_rate": 0.15,
        "appraisal_gain": 0.65,
        "regulation_threshold": 0.85,
        "regulation_factor": 0.80,
        "fear_weight": 1.0,
        "excitement_weight": 0.8,
        "trust_weight": 0.7,
        "frustration_weight": 0.9,
        "modulation_scale": 8.0,
        "blending_top_k": 2,
        "blending_min_threshold": 0.15,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def validate_config(config: Dict[str, Any]) -> None:
    """Validate critical configuration ranges and types."""
    env = config["environment"]
    grid_size = env["grid_size"]
    if len(grid_size) != 3 or any(int(dim) < 3 for dim in grid_size):
        raise ValueError(f"grid_size must be 3 integers >= 3, got {grid_size}")
    if int(env["num_agents"]) < 1:
        raise ValueError("num_agents must be >= 1")
    if int(env["max_steps_per_episode"]) < 1:
        raise ValueError("max_steps_per_episode must be >= 1")

    ql = config["q_learning"]
    if not (0.0 < float(ql["learning_rate"]) <= 1.0):
        raise ValueError("learning_rate must be in (0, 1]")
    if not (0.0 <= float(ql["discount_factor"]) <= 1.0):
        raise ValueError("discount_factor must be in [0, 1]")
    if not (0.0 <= float(ql["epsilon_min"]) <= float(ql["epsilon_start"]) <= 1.0):
        raise ValueError("epsilon bounds must satisfy 0 <= epsilon_min <= epsilon_start <= 1")

    emo = config["emotions"]
    if not (0.0 <= float(emo["decay_rate"]) <= 1.0):
        raise ValueError("decay_rate must be in [0, 1]")
    if not (0.0 <= float(emo["appraisal_gain"]) <= 1.0):
        raise ValueError("appraisal_gain must be in [0, 1]")


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration merged with defaults and validate it."""
    if config_path is None:
        config = deepcopy(DEFAULT_CONFIG)
        validate_config(config)
        return config

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping in {path}")

    config = _deep_merge(DEFAULT_CONFIG, raw)
    validate_config(config)
    return config
