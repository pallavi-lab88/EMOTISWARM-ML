"""Unit tests for RationalAgent, EmotionalAgent modulation, and Neutral equivalence."""

import numpy as np

from src.agents.emotional_agent import EmotionalAgent
from src.agents.rational_agent import RationalAgent
from src.emotions.emotion_blending import EmotionBlender
from src.emotions.occ_model import OCCEmotionModel
from src.environment.grid_world import CELL_DANGER, CELL_FREE
from src.reinforcement.q_learning import QLearningPolicy, encode_observation_state


def _sample_obs():
    return {
        "agent_id": 0,
        "position": (2, 2, 2),
        "goal": (5, 2, 2),
        "step_count": 1,
        "done": False,
        "goal_direction": (1, 0, 0),
        "manhattan_to_goal": 3,
        "neighbor_6_status": (CELL_DANGER, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE),
        "nearby_danger_count": 2,
        "nearby_obstacle_count": 0,
        "nearby_agents": [],
        "shared_adjacent_hazards": set(),
        "in_danger_zone": False,
        "in_safe_region": False,
        "env_changed": False,
    }


def test_disabled_emotional_modulation_equals_rational_agent():
    obs = _sample_obs()
    actions = list(range(7))

    rat_policy = QLearningPolicy(num_actions=7, epsilon_start=0.2, seed=123)
    emo_policy = QLearningPolicy(num_actions=7, epsilon_start=0.2, seed=123)

    rational = RationalAgent(agent_id=0, available_actions=actions, policy=rat_policy)
    emotional = EmotionalAgent(
        agent_id=0,
        available_actions=actions,
        policy=emo_policy,
        emotion_model=OCCEmotionModel(),
        emotion_blender=EmotionBlender(num_actions=7),
        emotion_mode="single",
        modulation_enabled=False,
    )

    rational.reset_episode(obs)
    emotional.reset_episode(obs)

    for _ in range(15):
        a_rat = rational.select_action(obs, epsilon=0.15)
        a_emo = emotional.select_action(obs, epsilon=0.15)
        assert a_rat == a_emo


def test_emotional_fear_modulation_steers_away_from_danger():
    obs = _sample_obs()
    state = encode_observation_state(obs)
    actions = list(range(7))

    # Give +X (danger) slightly higher Q-value than +Y (safe), so rational chooses +X
    rat_policy = QLearningPolicy(num_actions=7, epsilon_start=0.0, epsilon_min=0.0, seed=1)
    rat_policy.q_table[state] = np.array([1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])

    emo_policy = QLearningPolicy(num_actions=7, epsilon_start=0.0, epsilon_min=0.0, seed=1)
    emo_policy.q_table[state] = np.array([1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])

    rational = RationalAgent(0, actions, rat_policy)
    emo_model = OCCEmotionModel()
    emo_model.intensities["fear"] = 0.85
    emo_model.dominant_emotion = "fear"

    emotional = EmotionalAgent(
        0,
        actions,
        emo_policy,
        emotion_model=emo_model,
        emotion_blender=EmotionBlender(num_actions=7, modulation_scale=8.0),
        emotion_mode="single",
        modulation_enabled=True,
    )

    assert rational.select_action(obs, epsilon=0.0) == 0  # +X (danger)
    chosen = emotional.select_action(obs, epsilon=0.0)
    assert chosen != 0  # Fear avoids danger cell
