"""OCC-inspired computational emotion appraisal, intensity, decay, and regulation model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.environment.grid_world import CARDINAL_ACTIONS, CELL_BLOCKED, CELL_DANGER, CELL_FREE


ACTIVE_EMOTIONS: Tuple[str, ...] = ("fear", "excitement", "trust", "frustration")
EMOTION_NAMES: Tuple[str, ...] = ("fear", "excitement", "trust", "frustration", "neutral")

EMOTION_COLORS: Dict[str, str] = {
    "fear": "#EF4444",        # Red
    "excitement": "#FACC15",  # Yellow
    "trust": "#22C55E",       # Green
    "frustration": "#A855F7", # Purple
    "neutral": "#3B82F6",     # Blue
}


@dataclass
class AppraisalMemory:
    """Short-term memory of recent outcomes for deterministic OCC appraisal."""

    consecutive_failures: int = 0
    consecutive_progress: int = 0
    recent_danger_events: int = 0
    recent_cooperation_events: int = 0
    last_action: Optional[int] = None
    last_action_failed: bool = False
    last_distance_delta: int = 0


@dataclass
class EmotionTransition:
    """Record of a transition between dominant emotional states."""

    step: int
    from_emotion: str
    to_emotion: str
    intensities: Dict[str, float] = field(default_factory=dict)


class OCCEmotionModel:
    """Computational emotion model inspired by Ortony, Clore, and Collins (OCC).

    Emotions are represented as deterministic continuous variables in [0, 1].
    """

    def __init__(
        self,
        decay_rate: float = 0.15,
        appraisal_gain: float = 0.65,
        regulation_threshold: float = 0.85,
        regulation_factor: float = 0.80,
        activation_threshold: float = 0.15,
    ) -> None:
        if not (0.0 <= decay_rate <= 1.0):
            raise ValueError("decay_rate must be in [0, 1]")
        if not (0.0 <= appraisal_gain <= 1.0):
            raise ValueError("appraisal_gain must be in [0, 1]")
        if not (0.0 <= regulation_threshold <= 1.0):
            raise ValueError("regulation_threshold must be in [0, 1]")
        if not (0.0 <= regulation_factor <= 1.0):
            raise ValueError("regulation_factor must be in [0, 1]")

        self.decay_rate = float(decay_rate)
        self.appraisal_gain = float(appraisal_gain)
        self.regulation_threshold = float(regulation_threshold)
        self.regulation_factor = float(regulation_factor)
        self.activation_threshold = float(activation_threshold)

        self.intensities: Dict[str, float] = {name: 0.0 for name in ACTIVE_EMOTIONS}
        self.intensities["neutral"] = 1.0
        self.memory = AppraisalMemory()
        self.dominant_emotion: str = "neutral"
        self.transitions: List[EmotionTransition] = []
        self.intensity_history: List[Dict[str, float]] = []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "OCCEmotionModel":
        """Create an OCCEmotionModel from configuration dictionary."""
        emo = config.get("emotions", {})
        return cls(
            decay_rate=emo.get("decay_rate", 0.15),
            appraisal_gain=emo.get("appraisal_gain", 0.65),
            regulation_threshold=emo.get("regulation_threshold", 0.85),
            regulation_factor=emo.get("regulation_factor", 0.80),
            activation_threshold=emo.get("blending_min_threshold", 0.15),
        )

    def reset(self) -> None:
        """Reset emotional intensities, memory, and episode history."""
        self.intensities = {name: 0.0 for name in ACTIVE_EMOTIONS}
        self.intensities["neutral"] = 1.0
        self.memory = AppraisalMemory()
        self.dominant_emotion = "neutral"
        self.transitions = []
        self.intensity_history = []

    @staticmethod
    def _clip01(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def appraise_events(
        self,
        observation: Dict[str, Any],
        step_outcome: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Compute deterministic appraisal signals in [0, 1] for each active emotion."""
        neighbor_status = observation.get("neighbor_6_status", (0, 0, 0, 0, 0, 0))
        adjacent_danger = sum(1 for s in neighbor_status if s == CELL_DANGER)
        adjacent_blocked = sum(1 for s in neighbor_status if s == CELL_BLOCKED)
        nearby_danger_count = int(observation.get("nearby_danger_count", 0))
        nearby_agents = observation.get("nearby_agents", [])
        shared_hazards = observation.get("shared_adjacent_hazards", set())
        in_danger = bool(observation.get("in_danger_zone", False))
        in_safe = bool(observation.get("in_safe_region", False))

        outcome = step_outcome or {}
        invalid_move = bool(outcome.get("invalid_move", False))
        obstacle_collision = bool(outcome.get("obstacle_collision", False))
        agent_collision = bool(outcome.get("agent_collision", False))
        danger_encounter = bool(outcome.get("danger_encounter", False))
        reached_goal = bool(outcome.get("reached_goal", False))
        coop_events = int(outcome.get("cooperation_events", 0))
        dist_delta = int(outcome.get("distance_delta", 0))
        reward = float(outcome.get("reward", 0.0))

        # Update short-term event memory if a step outcome was provided
        if step_outcome is not None:
            failed = invalid_move or obstacle_collision or agent_collision
            self.memory.last_action = outcome.get("action", self.memory.last_action)
            self.memory.last_action_failed = failed or (dist_delta <= 0 and not reached_goal)
            self.memory.last_distance_delta = dist_delta

            if failed or (dist_delta <= 0 and not reached_goal):
                self.memory.consecutive_failures += 1
            else:
                self.memory.consecutive_failures = 0

            if dist_delta > 0 or reached_goal:
                self.memory.consecutive_progress += 1
            else:
                self.memory.consecutive_progress = 0

            if danger_encounter:
                self.memory.recent_danger_events += 1
            elif in_safe:
                self.memory.recent_danger_events = max(0, self.memory.recent_danger_events - 1)

            if coop_events > 0:
                self.memory.recent_cooperation_events += coop_events

        # 1. Fear appraisal: danger proximity, danger encounters, risky/collision outcomes
        fear_signal = (
            0.22 * min(1.0, nearby_danger_count / 3.0)
            + 0.25 * min(1.0, adjacent_danger / 2.0)
            + (0.80 if (danger_encounter or in_danger) else 0.0)
            + (0.35 if (obstacle_collision or agent_collision) else 0.0)
            + (0.10 * min(2, self.memory.recent_danger_events) if step_outcome is not None else 0.0)
            - (0.15 if in_safe else 0.0)
        )

        # 2. Excitement appraisal: positive rewards, goal progress, goal achievement
        excitement_signal = (
            (1.0 if reached_goal else 0.0)
            + (0.55 if dist_delta > 0 else 0.0)
            + (0.20 if reward > 0 else 0.0)
            + (0.10 * min(3, self.memory.consecutive_progress) if step_outcome is not None else 0.0)
        )

        # 3. Trust appraisal: genuine cooperation, neighbor hazard sharing, safe coordination
        trust_signal = (
            (0.65 * min(2, coop_events))
            + (0.30 if shared_hazards else 0.0)
            + (0.20 if nearby_agents and not agent_collision else 0.0)
            + (0.05 * min(3, self.memory.recent_cooperation_events) if step_outcome is not None else 0.0)
            - (0.50 if agent_collision else 0.0)
        )

        # 4. Frustration appraisal: repeated failures, blocked paths, collisions, lack of progress
        frustration_signal = (
            (0.55 if (invalid_move or obstacle_collision or agent_collision) else 0.0)
            + (0.20 if (step_outcome is not None and dist_delta <= 0 and not reached_goal) else 0.0)
            + 0.20 * min(1.0, adjacent_blocked / float(len(CARDINAL_ACTIONS)))
            + (0.15 * min(4, self.memory.consecutive_failures) if step_outcome is not None else 0.0)
            - (0.25 if dist_delta > 0 else 0.0)
        )

        return {
            "fear": self._clip01(fear_signal),
            "excitement": self._clip01(excitement_signal),
            "trust": self._clip01(trust_signal),
            "frustration": self._clip01(frustration_signal),
        }

    def update(
        self,
        observation: Dict[str, Any],
        step_outcome: Optional[Dict[str, Any]] = None,
        step_index: Optional[int] = None,
    ) -> Dict[str, float]:
        """Update emotional intensities with decay, appraisal, regulation, and transition tracking."""
        appraisals = self.appraise_events(observation, step_outcome=step_outcome)
        prev_dominant = self.dominant_emotion

        for emotion in ACTIVE_EMOTIONS:
            prev_i = self.intensities[emotion]
            decayed = (1.0 - self.decay_rate) * prev_i
            raw = decayed + self.appraisal_gain * appraisals[emotion] * (1.0 - prev_i)
            if raw > self.regulation_threshold:
                regulated = self.regulation_threshold + self.regulation_factor * (raw - self.regulation_threshold)
            else:
                regulated = raw
            self.intensities[emotion] = self._clip01(regulated)

        max_active = max(self.intensities[e] for e in ACTIVE_EMOTIONS)
        self.intensities["neutral"] = self._clip01(1.0 - max_active)

        new_dominant = self.get_dominant_emotion()
        self.dominant_emotion = new_dominant

        step_num = int(step_index if step_index is not None else observation.get("step_count", len(self.intensity_history)))
        if new_dominant != prev_dominant:
            self.transitions.append(
                EmotionTransition(
                    step=step_num,
                    from_emotion=prev_dominant,
                    to_emotion=new_dominant,
                    intensities=dict(self.intensities),
                )
            )

        self.intensity_history.append(dict(self.intensities))
        return dict(self.intensities)

    def get_dominant_emotion(self) -> str:
        """Return the active emotion with highest intensity >= activation_threshold, else 'neutral'."""
        best_emotion = max(ACTIVE_EMOTIONS, key=lambda e: self.intensities[e])
        if self.intensities[best_emotion] < self.activation_threshold:
            return "neutral"
        return best_emotion

    def get_top_emotions(self, k: int = 2, min_threshold: Optional[float] = None) -> List[Tuple[str, float]]:
        """Return up to k active emotions exceeding min_threshold, sorted descending by intensity."""
        threshold = self.activation_threshold if min_threshold is None else float(min_threshold)
        qualifying = [
            (e, self.intensities[e])
            for e in ACTIVE_EMOTIONS
            if self.intensities[e] >= threshold
        ]
        qualifying.sort(key=lambda item: (-item[1], ACTIVE_EMOTIONS.index(item[0])))
        return qualifying[:k]
