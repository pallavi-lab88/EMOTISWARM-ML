"""Base reinforcement learning agent abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.environment.grid_world import Position3D, StepOutcome
from src.reinforcement.q_learning import QLearningPolicy, StateKey, encode_observation_state


class BaseAgent(ABC):
    """Abstract base class for tabular Q-Learning agents in the 3D swarm."""

    def __init__(
        self,
        agent_id: int,
        available_actions: List[int],
        policy: QLearningPolicy,
        agent_type: str = "base",
    ) -> None:
        self.agent_id = int(agent_id)
        self.available_actions = list(available_actions)
        self.policy = policy
        self.agent_type = agent_type

        self.current_position: Optional[Position3D] = None
        self.current_state: Optional[StateKey] = None
        self.goal_completed: bool = False

        # Per-episode tracking
        self.reward_history: List[float] = []
        self.external_reward_history: List[float] = []
        self.obstacle_collisions: int = 0
        self.agent_collisions: int = 0
        self.invalid_moves: int = 0
        self.danger_encounters: int = 0
        self.cooperation_events: int = 0
        self.steps_taken: int = 0
        self.collision_history: List[Tuple[int, str]] = []

    def reset_episode(self, initial_observation: Dict[str, Any]) -> None:
        """Reset episode-level counters and set initial position and state."""
        self.current_position = initial_observation["position"]
        self.current_state = encode_observation_state(initial_observation)
        self.goal_completed = bool(initial_observation.get("done", False))
        self.reward_history = []
        self.external_reward_history = []
        self.obstacle_collisions = 0
        self.agent_collisions = 0
        self.invalid_moves = 0
        self.danger_encounters = 0
        self.cooperation_events = 0
        self.steps_taken = 0
        self.collision_history = []

    @abstractmethod
    def select_action(self, observation: Dict[str, Any], epsilon: Optional[float] = None) -> int:
        """Select an action given the current observation."""

    def observe_and_learn(
        self,
        state: StateKey,
        action: int,
        outcome: StepOutcome,
        next_observation: Dict[str, Any],
        learn: bool = True,
    ) -> Optional[float]:
        """Record step metrics and update Q-table if learning is enabled."""
        self.current_position = next_observation["position"]
        next_state = encode_observation_state(next_observation)
        self.current_state = next_state
        self.goal_completed = bool(outcome.done)

        self.steps_taken += 1
        self.reward_history.append(outcome.reward)
        self.external_reward_history.append(outcome.external_reward)

        if outcome.obstacle_collision:
            self.obstacle_collisions += 1
            self.collision_history.append((self.steps_taken, "obstacle"))
        if outcome.agent_collision:
            self.agent_collisions += 1
            self.collision_history.append((self.steps_taken, "agent"))
        if outcome.invalid_move:
            self.invalid_moves += 1
        if outcome.danger_encounter:
            self.danger_encounters += 1
        if outcome.cooperation_events > 0:
            self.cooperation_events += outcome.cooperation_events

        if learn:
            return self.policy.update(state, action, outcome.reward, next_state, outcome.done)
        return None

    def get_emotion_state(self) -> Dict[str, Any]:
        """Return current emotional state metadata (rational baseline defaults to neutral)."""
        return {
            "dominant_emotion": "neutral",
            "blend_label": "neutral",
            "intensities": {
                "fear": 0.0,
                "excitement": 0.0,
                "trust": 0.0,
                "frustration": 0.0,
                "neutral": 1.0,
            },
        }

    def save_policy(self, path: str | Path) -> None:
        """Persist the agent's Q-table policy to disk."""
        self.policy.save(path)

    def load_policy(self, path: str | Path, seed: Optional[int] = None) -> None:
        """Load a saved Q-table policy from disk."""
        self.policy = QLearningPolicy.load(path, seed=seed)
