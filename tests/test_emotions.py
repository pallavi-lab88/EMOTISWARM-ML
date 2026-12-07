"""Unit tests for OCC emotion appraisal, bounded intensities, decay, transitions, and blending."""

from src.emotions.emotion_blending import EmotionBlender
from src.emotions.occ_model import ACTIVE_EMOTIONS, EMOTION_NAMES, OCCEmotionModel
from src.environment.grid_world import CELL_BLOCKED, CELL_DANGER, CELL_FREE


def _base_obs():
    return {
        "position": (3, 3, 3),
        "goal_direction": (1, 0, 0),
        "neighbor_6_status": (CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE),
        "nearby_danger_count": 0,
        "nearby_obstacle_count": 0,
        "nearby_agents": [],
        "shared_adjacent_hazards": set(),
        "in_danger_zone": False,
        "in_safe_region": False,
        "step_count": 1,
    }


def test_emotion_intensity_bounds_and_activation():
    model = OCCEmotionModel()
    obs = _base_obs()
    obs["nearby_danger_count"] = 5
    obs["neighbor_6_status"] = (CELL_DANGER, CELL_DANGER, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE)
    obs["in_danger_zone"] = True

    for step in range(25):
        intensities = model.update(
            obs,
            step_outcome={"danger_encounter": True, "obstacle_collision": True, "distance_delta": -1, "reward": -20.0},
            step_index=step,
        )
        for name in EMOTION_NAMES:
            assert 0.0 <= intensities[name] <= 1.0

    assert model.dominant_emotion in ("fear", "frustration")
    assert model.intensities["fear"] > 0.5
    assert len(model.transitions) >= 1


def test_emotion_decay_toward_neutral():
    model = OCCEmotionModel(decay_rate=0.3, appraisal_gain=0.6)
    obs = _base_obs()
    obs["in_danger_zone"] = True
    model.update(obs, step_outcome={"danger_encounter": True, "distance_delta": -1}, step_index=0)
    peak_fear = model.intensities["fear"]
    assert peak_fear > 0.3

    calm_obs = _base_obs()
    calm_obs["in_safe_region"] = True
    for step in range(1, 20):
        model.update(calm_obs, step_outcome=None, step_index=step)

    assert model.intensities["fear"] < peak_fear
    assert model.intensities["fear"] < 0.05
    assert model.dominant_emotion == "neutral"


def test_emotion_blending_weights_and_conflict_resolution():
    model = OCCEmotionModel()
    model.intensities["fear"] = 0.75
    model.intensities["trust"] = 0.25
    model.intensities["excitement"] = 0.05
    model.intensities["frustration"] = 0.05
    model.intensities["neutral"] = 0.25

    obs = _base_obs()
    # +X is danger, +Y is free
    obs["neighbor_6_status"] = (CELL_DANGER, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE)
    obs["shared_adjacent_hazards"] = {(4, 3, 3)}

    blender = EmotionBlender(num_actions=7, modulation_scale=8.0, blending_min_threshold=0.15)
    bias, meta = blender.compute_modulation(model, obs, mode="blended")

    assert meta["active_emotions"] == ["fear", "trust"]
    assert abs(sum(meta["weights"].values()) - 1.0) < 1e-9
    assert abs(meta["weights"]["fear"] - 0.75) < 1e-9
    assert abs(meta["weights"]["trust"] - 0.25) < 1e-9
    # Action 0 (+X) is both danger and shared hazard -> strong negative bias vs +Y (action 2)
    assert bias[0] < 0.0
    assert bias[2] > bias[0]


def test_frustration_penalizes_repeated_failed_action():
    model = OCCEmotionModel()
    obs = _base_obs()
    obs["neighbor_6_status"] = (CELL_BLOCKED, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE, CELL_FREE)
    for step in range(4):
        model.update(
            obs,
            step_outcome={"action": 0, "obstacle_collision": True, "distance_delta": 0, "reward": -10.0},
            step_index=step,
        )
    assert model.intensities["frustration"] > 0.4
    blender = EmotionBlender(num_actions=7)
    prefs = blender.compute_action_preferences(
        "frustration", obs, last_action=0, last_action_failed=True
    )
    assert prefs[0] < 0.0
    assert prefs[1] > 0.0
