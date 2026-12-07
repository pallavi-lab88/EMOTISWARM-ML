"""OCC-inspired emotional Q-Learning agent supporting single and blended emotion modulation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.agents.base_agent import BaseAgent
from src.emotions.emotion_blending import EmotionBlender
from src.emotions.occ_model import OCCEmotionModel
from src.environment.grid_world import StepOutcome
from src.reinforcement.q_learning import QLearningPolicy, StateKey, encode_observation_state


class EmotionalAgent(BaseAgent):
    """Q-Learning agent with separate OCC emotional appraisal and action modulation."""

    def __init__(
        self,
        agent_id: int,
        available_actions: List[int],
        policy: QLearningPolicy,
        emotion_model: OCCEmotionModel,
        emotion_blender: EmotionBlender,
        emotion_mode: str = "single",
        blended_pair: Optional[Tuple[str, str]] = None,
        modulation_enabled: bool = True,
    ) -> None:
        if emotion_mode not in ("single", "blended"):
            raise ValueError(f"emotion_mode must be 'single' or 'blended', got {emotion_mode}")

        agent_type = f"emotional_{emotion_mode}"
        super().__init__(
            agent_id=agent_id,
            available_actions=available_actions,
            policy=policy,
            agent_type=agent_type,
        )
        self.emotion_model = emotion_model
        self.emotion_blender = emotion_blender
        self.emotion_mode = emotion_mode
        self.blended_pair = blended_pair
        self.modulation_enabled = bool(modulation_enabled)
        self.last_modulation_meta: Dict[str, Any] = {
            "active_emotions": [],
            "weights": {},
            "label": "neutral",
        }
        self.modulation_history: List[str] = []

    def set_modulation_enabled(self, enabled: bool) -> None:
        """Enable or disable emotional modulation (disabling yields rational equivalence)."""
        self.modulation_enabled = bool(enabled)

    def reset_episode(self, initial_observation: Dict[str, Any]) -> None:
        """Reset episode metrics and perform initial emotional appraisal."""
        super().reset_episode(initial_observation)
        self.emotion_model.reset()
        self.modulation_history = []
        if self.modulation_enabled:
            self.emotion_model.update(initial_observation, step_outcome=None, step_index=0)
        self.last_modulation_meta = {
            "active_emotions": [],
            "weights": {},
            "label": self.emotion_model.dominant_emotion if self.modulation_enabled else "neutral",
        }

    def select_action(self, observation: Dict[str, Any], epsilon: Optional[float] = None) -> int:
        """Select action via epsilon-greedy over Q(s, a) + emotion modulation bias."""
        state = encode_observation_state(observation)
        self.current_state = state

        if not self.modulation_enabled:
            self.last_modulation_meta = {"active_emotions": [], "weights": {}, "label": "neutral"}
            return self.policy.select_action(state, epsilon=epsilon, action_biases=None)

        mode = self.emotion_mode
        biases, meta = self.emotion_blender.compute_modulation(
            self.emotion_model,
            observation,
            mode=mode,
            blended_pair=self.blended_pair,
        )
        self.last_modulation_meta = meta
        self.modulation_history.append(meta["label"])
        return self.policy.select_action(state, epsilon=epsilon, action_biases=biases)

    def observe_and_learn(
        self,
        state: StateKey,
        action: int,
        outcome: StepOutcome,
        next_observation: Dict[str, Any],
        learn: bool = True,
    ) -> Optional[float]:
        """Update Q-values from external reward and appraise step outcome into OCC emotions."""
        td_error = super().observe_and_learn(
            state=state,
            action=action,
            outcome=outcome,
            next_observation=next_observation,
            learn=learn,
        )

        if self.modulation_enabled:
            outcome_dict = {
                "action": action,
                "reward": outcome.external_reward,
                "invalid_move": outcome.invalid_move,
                "obstacle_collision": outcome.obstacle_collision,
                "agent_collision": outcome.agent_collision,
                "danger_encounter": outcome.danger_encounter,
                "reached_goal": outcome.reached_goal,
                "cooperation_events": outcome.cooperation_events,
                "distance_delta": outcome.distance_delta,
            }
            self.emotion_model.update(
                next_observation,
                step_outcome=outcome_dict,
                step_index=self.steps_taken,
            )
        return td_error

    def get_emotion_state(self) -> Dict[str, Any]:
        """Return current dominant emotion, blend label, and intensity vector."""
        if not self.modulation_enabled:
            return super().get_emotion_state()
        return {
            "dominant_emotion": self.emotion_model.dominant_emotion,
            "blend_label": self.last_modulation_meta.get("label", self.emotion_model.dominant_emotion),
            "intensities": dict(self.emotion_model.intensities),
            "transitions": [
                {
                    "step": t.step,
                    "from": t.from_emotion,
                    "to": t.to_emotion,
                }
                for t in self.emotion_model.transitions
            ],
        }
