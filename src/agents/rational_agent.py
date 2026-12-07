"""Conventional rational tabular Q-Learning agent."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.agents.base_agent import BaseAgent
from src.reinforcement.q_learning import QLearningPolicy, encode_observation_state


class RationalAgent(BaseAgent):
    """Rational agent driven purely by tabular Q-Learning without emotional modulation."""

    def __init__(
        self,
        agent_id: int,
        available_actions: List[int],
        policy: QLearningPolicy,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            available_actions=available_actions,
            policy=policy,
            agent_type="rational",
        )

    def select_action(self, observation: Dict[str, Any], epsilon: Optional[float] = None) -> int:
        """Select action strictly via epsilon-greedy Q-Learning."""
        state = encode_observation_state(observation)
        self.current_state = state
        return self.policy.select_action(state, epsilon=epsilon, action_biases=None)
