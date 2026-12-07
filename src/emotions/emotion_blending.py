"""Emotion-dependent action preference computation and dual-emotion blending."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.emotions.occ_model import ACTIVE_EMOTIONS, OCCEmotionModel
from src.environment.grid_world import ACTION_DELTAS, CARDINAL_ACTIONS, CELL_BLOCKED, CELL_DANGER, CELL_FREE


BLENDED_COMBINATIONS: Tuple[Tuple[str, str], ...] = (
    ("fear", "trust"),
    ("fear", "frustration"),
    ("excitement", "trust"),
    ("excitement", "frustration"),
    ("trust", "frustration"),
)


class EmotionBlender:
    """Translates OCC emotional intensities into action-selection modulation biases."""

    def __init__(
        self,
        num_actions: int = 7,
        modulation_scale: float = 8.0,
        emotion_weights: Optional[Dict[str, float]] = None,
        blending_min_threshold: float = 0.15,
    ) -> None:
        self.num_actions = int(num_actions)
        self.modulation_scale = float(modulation_scale)
        default_weights = {
            "fear": 1.0,
            "excitement": 0.8,
            "trust": 0.7,
            "frustration": 0.9,
        }
        self.emotion_weights = {**default_weights, **(emotion_weights or {})}
        self.blending_min_threshold = float(blending_min_threshold)

    @classmethod
    def from_config(cls, config: Dict[str, Any], num_actions: int) -> "EmotionBlender":
        """Build EmotionBlender from configuration dictionary."""
        emo = config.get("emotions", {})
        weights = {
            "fear": float(emo.get("fear_weight", 1.0)),
            "excitement": float(emo.get("excitement_weight", 0.8)),
            "trust": float(emo.get("trust_weight", 0.7)),
            "frustration": float(emo.get("frustration_weight", 0.9)),
        }
        return cls(
            num_actions=num_actions,
            modulation_scale=float(emo.get("modulation_scale", 8.0)),
            emotion_weights=weights,
            blending_min_threshold=float(emo.get("blending_min_threshold", 0.15)),
        )

    def compute_action_preferences(
        self,
        emotion: str,
        observation: Dict[str, Any],
        last_action: Optional[int] = None,
        last_action_failed: bool = False,
    ) -> np.ndarray:
        """Compute normalized per-action preference vector p_e(s, a) in [-1, 1] for one emotion."""
        prefs = np.zeros(self.num_actions, dtype=np.float64)
        if emotion == "neutral" or emotion not in ACTIVE_EMOTIONS:
            return prefs

        pos = observation["position"]
        goal_dir = observation["goal_direction"]
        neighbor_status = observation["neighbor_6_status"]
        shared_hazards = observation.get("shared_adjacent_hazards", set())
        nearby_agents = observation.get("nearby_agents", [])
        nearby_pos_set = {item[1] for item in nearby_agents}

        if emotion == "fear":
            for a in CARDINAL_ACTIONS:
                status = neighbor_status[a]
                if status == CELL_DANGER:
                    prefs[a] = -1.0
                elif status == CELL_BLOCKED:
                    prefs[a] = -0.6
                else:
                    prefs[a] = 0.5
            if self.num_actions > 6:
                danger_adj = sum(1 for s in neighbor_status if s == CELL_DANGER)
                prefs[6] = 0.25 if danger_adj >= 2 else -0.1

        elif emotion == "excitement":
            for a in CARDINAL_ACTIONS:
                dx, dy, dz = ACTION_DELTAS[a]
                status = neighbor_status[a]
                alignment = dx * goal_dir[0] + dy * goal_dir[1] + dz * goal_dir[2]
                if status == CELL_FREE:
                    prefs[a] = 0.8 if alignment > 0 else (-0.3 if alignment < 0 else 0.0)
                elif status == CELL_DANGER:
                    prefs[a] = 0.1 if alignment > 0 else -0.5
                else:
                    prefs[a] = -0.6
            if self.num_actions > 6:
                prefs[6] = -0.4

        elif emotion == "trust":
            for a in CARDINAL_ACTIONS:
                dx, dy, dz = ACTION_DELTAS[a]
                target = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
                status = neighbor_status[a]
                if target in shared_hazards:
                    prefs[a] = -0.9
                elif target in nearby_pos_set:
                    prefs[a] = -0.8
                elif status == CELL_FREE:
                    prefs[a] = 0.65 if shared_hazards else 0.3
                elif status == CELL_DANGER:
                    prefs[a] = -0.5
                else:
                    prefs[a] = -0.4
            if self.num_actions > 6:
                prefs[6] = 0.2 if shared_hazards else 0.0

        elif emotion == "frustration":
            for a in CARDINAL_ACTIONS:
                status = neighbor_status[a]
                if status == CELL_BLOCKED:
                    prefs[a] = -0.7
                elif status == CELL_DANGER:
                    prefs[a] = -0.3
                else:
                    if last_action is not None and a == last_action and last_action_failed:
                        prefs[a] = -0.85
                    elif last_action is not None and a != last_action:
                        prefs[a] = 0.65
                    else:
                        prefs[a] = 0.25
            if self.num_actions > 6:
                prefs[6] = -0.75 if last_action_failed else -0.2

        return np.clip(prefs, -1.0, 1.0)

    def compute_modulation(
        self,
        emotion_model: OCCEmotionModel,
        observation: Dict[str, Any],
        mode: str = "single",
        blended_pair: Optional[Tuple[str, str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute action bias vector M(s, a) and metadata for single or blended emotion mode.

        Modes:
          - 'disabled' / 'rational': zero vector, no modulation.
          - 'single': uses dominant active emotion (or zero if neutral).
          - 'blended': combines up to two active emotions with normalized intensity weights.
        """
        zero_bias = np.zeros(self.num_actions, dtype=np.float64)
        if mode in ("disabled", "rational"):
            return zero_bias, {"active_emotions": [], "weights": {}, "label": "neutral"}

        last_action = emotion_model.memory.last_action
        last_failed = emotion_model.memory.last_action_failed

        if mode == "single":
            dominant = emotion_model.get_dominant_emotion()
            if dominant == "neutral":
                return zero_bias, {"active_emotions": [], "weights": {}, "label": "neutral"}
            intensity = emotion_model.intensities[dominant]
            weight = self.emotion_weights.get(dominant, 1.0)
            prefs = self.compute_action_preferences(dominant, observation, last_action, last_failed)
            bias = self.modulation_scale * weight * intensity * prefs
            return bias, {
                "active_emotions": [dominant],
                "weights": {dominant: 1.0},
                "label": dominant,
            }

        if mode == "blended":
            if blended_pair is not None:
                e1, e2 = blended_pair
                candidates = [
                    (e, emotion_model.intensities[e])
                    for e in (e1, e2)
                    if e in ACTIVE_EMOTIONS and emotion_model.intensities[e] >= self.blending_min_threshold
                ]
            else:
                candidates = emotion_model.get_top_emotions(k=2, min_threshold=self.blending_min_threshold)

            if not candidates:
                return zero_bias, {"active_emotions": [], "weights": {}, "label": "neutral"}

            if len(candidates) == 1:
                emo_name, intensity = candidates[0]
                weight = self.emotion_weights.get(emo_name, 1.0)
                prefs = self.compute_action_preferences(emo_name, observation, last_action, last_failed)
                bias = self.modulation_scale * weight * intensity * prefs
                return bias, {
                    "active_emotions": [emo_name],
                    "weights": {emo_name: 1.0},
                    "label": emo_name,
                }

            (e1, i1), (e2, i2) = candidates[0], candidates[1]
            total_i = i1 + i2
            norm_w1 = i1 / total_i if total_i > 0 else 0.5
            norm_w2 = i2 / total_i if total_i > 0 else 0.5

            p1 = self.compute_action_preferences(e1, observation, last_action, last_failed)
            p2 = self.compute_action_preferences(e2, observation, last_action, last_failed)

            w1 = self.emotion_weights.get(e1, 1.0)
            w2 = self.emotion_weights.get(e2, 1.0)

            bias = self.modulation_scale * (norm_w1 * w1 * i1 * p1 + norm_w2 * w2 * i2 * p2)
            label = f"{e1}+{e2}"
            return bias, {
                "active_emotions": [e1, e2],
                "weights": {e1: norm_w1, e2: norm_w2},
                "label": label,
            }

        raise ValueError(f"Unsupported emotion modulation mode: {mode}")
