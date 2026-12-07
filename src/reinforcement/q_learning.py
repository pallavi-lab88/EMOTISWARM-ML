"""Tabular Q-Learning implementation with compact 3D state encoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


StateKey = Tuple[int, ...]


def encode_observation_state(observation: Dict[str, Any]) -> StateKey:
    """Encode an agent's local 3D observation into a compact hashable state tuple.

    Components (9 integers, max theoretical size 27 * 3^3 * 2^3 = 5,832 states):
      - goal_direction (gx, gy, gz) in {-1, 0, 1}^3
      - goal-axis neighbor statuses (sx, sy, sz) in {0: free, 1: blocked, 2: danger}^3
        encoding the status of the step along each active goal axis
      - any_adj_danger (0 or 1): whether any 6-neighbor is a danger zone
      - any_adj_blocked (0 or 1): whether any 6-neighbor is blocked
      - shared_alert (0 or 1): whether a cooperating neighbor alerted an adjacent hazard
    """
    gx, gy, gz = observation["goal_direction"]
    n0, n1, n2, n3, n4, n5 = observation["neighbor_6_status"]

    sx = n0 if gx > 0 else (n1 if gx < 0 else 0)
    sy = n2 if gy > 0 else (n3 if gy < 0 else 0)
    sz = n4 if gz > 0 else (n5 if gz < 0 else 0)
    any_danger = 1 if any(s == 2 for s in (n0, n1, n2, n3, n4, n5)) else 0
    any_blocked = 1 if any(s == 1 for s in (n0, n1, n2, n3, n4, n5)) else 0
    shared_alert = 1 if observation.get("shared_adjacent_hazards") else 0
    return (int(gx), int(gy), int(gz), int(sx), int(sy), int(sz), any_danger, any_blocked, shared_alert)


class QLearningPolicy:
    """Tabular Q-Learning policy supporting epsilon-greedy selection and optional action modulation."""

    def __init__(
        self,
        num_actions: int = 7,
        learning_rate: float = 0.15,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.985,
        seed: Optional[int] = 42,
    ) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        if not (0.0 < learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1]")
        if not (0.0 <= discount_factor <= 1.0):
            raise ValueError("discount_factor must be in [0, 1]")
        if not (0.0 <= epsilon_min <= epsilon_start <= 1.0):
            raise ValueError("Require 0 <= epsilon_min <= epsilon_start <= 1")

        self.num_actions = int(num_actions)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon_start)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.q_table: Dict[StateKey, np.ndarray] = {}
        self.update_count: int = 0

    def get_q_values(self, state: StateKey, create_if_missing: bool = True) -> np.ndarray:
        """Return Q-value vector for state; only inserts into Q-table when create_if_missing=True."""
        if state not in self.q_table:
            if not create_if_missing:
                return np.zeros(self.num_actions, dtype=np.float64)
            self.q_table[state] = np.zeros(self.num_actions, dtype=np.float64)
        return self.q_table[state]

    def select_action(
        self,
        state: StateKey,
        epsilon: Optional[float] = None,
        action_biases: Optional[np.ndarray] = None,
    ) -> int:
        """Select an action using epsilon-greedy over Q(s, a) + optional action_biases."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.num_actions))

        q_vals = self.get_q_values(state, create_if_missing=False)
        if action_biases is not None:
            if len(action_biases) != self.num_actions:
                raise ValueError(
                    f"action_biases length {len(action_biases)} != num_actions {self.num_actions}"
                )
            effective_values = q_vals + action_biases
        else:
            effective_values = q_vals

        max_val = float(np.max(effective_values))
        best_actions = np.flatnonzero(np.isclose(effective_values, max_val, atol=1e-12))
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(best_actions[int(self.rng.integers(0, len(best_actions)))])

    def update(
        self,
        state: StateKey,
        action: int,
        reward: float,
        next_state: StateKey,
        done: bool,
    ) -> float:
        """Apply the standard Q-Learning update and return the TD error."""
        q_vals = self.get_q_values(state)
        current_q = float(q_vals[action])

        if done:
            # Terminal states must not bootstrap future rewards
            target = float(reward)
        else:
            next_max_q = float(np.max(self.get_q_values(next_state)))
            target = float(reward) + self.discount_factor * next_max_q

        td_error = target - current_q
        q_vals[action] = current_q + self.learning_rate * td_error
        self.update_count += 1
        return td_error

    def decay_epsilon(self) -> float:
        """Decay exploration probability down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def reseed(self, seed: Optional[int]) -> None:
        """Reset the policy's exploration RNG without altering learned Q-values."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize policy parameters and Q-table to a JSON-compatible dictionary."""
        return {
            "num_actions": self.num_actions,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "update_count": self.update_count,
            "q_table": {",".join(map(str, k)): v.tolist() for k, v in self.q_table.items()},
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any], seed: Optional[int] = None) -> "QLearningPolicy":
        """Reconstruct a QLearningPolicy from a serialized dictionary."""
        policy = cls(
            num_actions=payload["num_actions"],
            learning_rate=payload["learning_rate"],
            discount_factor=payload["discount_factor"],
            epsilon_start=payload["epsilon_start"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
            seed=seed,
        )
        policy.epsilon = float(payload.get("epsilon", policy.epsilon_min))
        policy.update_count = int(payload.get("update_count", 0))
        for k_str, vals in payload.get("q_table", {}).items():
            key = tuple(int(part) for part in k_str.split(","))
            policy.q_table[key] = np.asarray(vals, dtype=np.float64)
        return policy

    def save(self, path: str | Path) -> None:
        """Save policy and Q-table to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str | Path, seed: Optional[int] = None) -> "QLearningPolicy":
        """Load policy and Q-table from a JSON file."""
        source = Path(path)
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload, seed=seed)
