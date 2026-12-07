"""Integration tests for multi-agent simulation, fair comparison, frozen eval, and reproducibility."""

import numpy as np

from evaluate import run_evaluation_pipeline
from src.environment.grid_world import GridWorld3D
from src.simulation.swarm_simulator import SwarmSimulator, build_agent_swarm
from src.utils.config_loader import load_config
from train import run_training_pipeline


def test_reproducibility_and_equivalent_environment_conditions():
    cfg = load_config("config/demo.yaml")
    cfg["environment"]["num_agents"] = 3
    cfg["environment"]["max_steps_per_episode"] = 30

    def _run(cat: str, seed: int):
        env = GridWorld3D.from_config(cfg, seed=seed)
        agents = build_agent_swarm(cat, cfg, num_agents=3, num_actions=env.num_actions, agent_seed=seed)
        sim = SwarmSimulator(env, agents, agent_category=cat)
        res = sim.run_episode(episode_index=0, env_seed=seed, regenerate_env=True, learn=True)
        return env.layout, res

    layout_r1, res_r1 = _run("rational", 77)
    layout_r2, res_r2 = _run("rational", 77)
    layout_e, _ = _run("single_emotion", 77)

    # Same seed yields identical trajectory & reward
    assert res_r1.total_external_reward == res_r2.total_external_reward
    assert res_r1.obstacle_collisions == res_r2.obstacle_collisions

    # Rational and emotional receive identical layouts (starts, goals, static obstacles, danger zones)
    assert layout_r1.starts == layout_e.starts
    assert layout_r1.goals == layout_e.goals
    assert layout_r1.static_obstacles == layout_e.static_obstacles
    assert layout_r1.danger_zones == layout_e.danger_zones


def test_frozen_q_tables_during_evaluation():
    cfg = load_config("config/demo.yaml")
    cfg["environment"]["max_steps_per_episode"] = 25
    env = GridWorld3D.from_config(cfg, seed=50)
    agents = build_agent_swarm("blended_emotion", cfg, num_agents=env.num_agents, num_actions=env.num_actions, agent_seed=50)
    sim = SwarmSimulator(env, agents, agent_category="blended_emotion")

    # Train 3 episodes
    for i in range(3):
        sim.run_episode(episode_index=i, env_seed=50 + i, regenerate_env=True, learn=True)

    snapshot_before = {
        a.agent_id: {k: v.copy() for k, v in a.policy.q_table.items()}
        for a in agents
    }
    updates_before = [a.policy.update_count for a in agents]

    # Evaluate with learn=False
    sim.run_episode(episode_index=0, env_seed=999, regenerate_env=True, learn=False, epsilon=0.05)

    for a in agents:
        assert a.policy.update_count == updates_before[a.agent_id]
        assert set(a.policy.q_table.keys()) == set(snapshot_before[a.agent_id].keys())
        for k, arr in a.policy.q_table.items():
            assert np.array_equal(arr, snapshot_before[a.agent_id][k])


def test_end_to_end_tiny_train_and_evaluate(tmp_path):
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    run_training_pipeline(
        config_path="config/demo.yaml",
        episodes_override=6,
        seed_override=12,
        models_dir=models_dir,
        results_dir=results_dir,
        verbose=False,
    )
    eval_out = run_evaluation_pipeline(
        config_path="config/demo.yaml",
        models_dir=models_dir,
        results_dir=results_dir,
        figures_dir=figures_dir,
        eval_seeds_override=[201, 202],
        episodes_override=3,
        generate_plots=True,
        verbose=False,
    )
    assert (results_dir / "comparison_results.csv").exists()
    assert (results_dir / "comparison_results.json").exists()
    assert len(eval_out["figures"]) == 10
    for fig_path in eval_out["figures"]:
        assert (figures_dir / fig_path.split("\\")[-1].split("/")[-1]).exists()
