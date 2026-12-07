"""Unit tests for 3D GridWorld environment, reachability, collisions, hazards, and cooperation."""

from src.environment.grid_world import ACTION_DELTAS, GridWorld3D


def test_grid_initialization_and_reachability():
    for seed in (1, 7, 42, 99):
        env = GridWorld3D(
            grid_size=(8, 8, 8),
            num_agents=4,
            num_static_obstacles=40,
            num_dynamic_obstacles=3,
            num_danger_zones=20,
            num_safe_regions=8,
            seed=seed,
        )
        assert env.grid_size == (8, 8, 8)
        assert len(env.layout.starts) == 4
        assert len(env.layout.goals) == 4
        for aid in range(4):
            start = env.layout.starts[aid]
            goal = env.layout.goals[aid]
            assert start != goal
            assert env.has_path(start, goal, env.layout.static_obstacles)


def test_valid_movement_and_all_axes():
    env = GridWorld3D(
        grid_size=(6, 6, 6),
        num_agents=1,
        num_static_obstacles=0,
        num_dynamic_obstacles=0,
        num_danger_zones=0,
        num_safe_regions=0,
        seed=10,
    )
    env.layout.starts[0] = (2, 2, 2)
    env.layout.goals[0] = (5, 5, 5)
    env.reset(regenerate=False)

    for action in (0, 1, 2, 3, 4, 5, 6):
        before = env.agent_positions[0]
        outcome = env.step_agent(0, action)
        dx, dy, dz = ACTION_DELTAS[action]
        expected = (before[0] + dx, before[1] + dy, before[2] + dz)
        assert outcome.new_position == expected
        assert not outcome.invalid_move
        assert outcome.external_reward == -1.0


def test_boundary_restriction_penalty():
    env = GridWorld3D(
        grid_size=(5, 5, 5),
        num_agents=1,
        num_static_obstacles=0,
        num_dynamic_obstacles=0,
        num_danger_zones=0,
        seed=11,
    )
    env.layout.starts[0] = (0, 2, 2)
    env.layout.goals[0] = (4, 4, 4)
    env.reset(regenerate=False)

    # Action 1 is -X -> out of bounds
    outcome = env.step_agent(0, 1)
    assert outcome.invalid_move is True
    assert outcome.new_position == (0, 2, 2)
    assert outcome.external_reward == -5.0


def test_obstacle_collision_and_danger_and_goal():
    env = GridWorld3D(
        grid_size=(5, 5, 5),
        num_agents=1,
        num_static_obstacles=0,
        num_dynamic_obstacles=0,
        num_danger_zones=0,
        seed=12,
    )
    env.layout.starts[0] = (1, 1, 1)
    env.layout.goals[0] = (2, 1, 1)
    env.layout.static_obstacles = {(0, 1, 1)}
    env.layout.danger_zones = {(1, 2, 1)}
    env.reset(regenerate=False)

    # Hit static obstacle (-X)
    obs_hit = env.step_agent(0, 1)
    assert obs_hit.obstacle_collision is True
    assert obs_hit.new_position == (1, 1, 1)
    assert obs_hit.external_reward == -10.0

    # Enter danger zone (+Y)
    dng_hit = env.step_agent(0, 2)
    assert dng_hit.danger_encounter is True
    assert dng_hit.new_position == (1, 2, 1)
    assert dng_hit.external_reward == -21.0  # -1 move + -20 danger

    # Step back (-Y) then move to goal (+X)
    env.step_agent(0, 3)
    goal_hit = env.step_agent(0, 0)
    assert goal_hit.reached_goal is True
    assert goal_hit.done is True
    assert goal_hit.external_reward == 99.0  # -1 move + 100 goal


def test_agent_collision_detection():
    env = GridWorld3D(
        grid_size=(5, 5, 5),
        num_agents=2,
        num_static_obstacles=0,
        num_dynamic_obstacles=0,
        num_danger_zones=0,
        seed=13,
    )
    env.layout.starts = {0: (1, 1, 1), 1: (2, 1, 1)}
    env.layout.goals = {0: (4, 4, 4), 1: (4, 3, 4)}
    env.reset(regenerate=False)

    # Agent 0 tries to step +X into Agent 1
    outcome = env.step_agent(0, 0)
    assert outcome.agent_collision is True
    assert outcome.new_position == (1, 1, 1)
    assert outcome.external_reward == -10.0


def test_cooperation_non_farmable_and_genuine():
    env = GridWorld3D(
        grid_size=(7, 7, 7),
        num_agents=2,
        num_static_obstacles=0,
        num_dynamic_obstacles=0,
        num_danger_zones=0,
        communication_radius=2,
        sensor_radius=1,
        seed=14,
    )
    # Agent 0 is at (2, 2, 2) sensing danger at (3, 2, 2) within sensor_radius=1.
    # Agent 1 is at (1, 2, 2), distance=1 from Agent 0, distance=2 from danger (3,2,2) so outside Agent 1's sensor_radius=1!
    env.layout.starts = {0: (2, 2, 2), 1: (1, 2, 2)}
    env.layout.goals = {0: (6, 6, 6), 1: (6, 5, 6)}
    env.layout.danger_zones = {(3, 2, 2)}
    env.reset(regenerate=False)

    # Agent 0 shared (3,2,2) with Agent 1 on reset
    assert (3, 2, 2) in env.shared_hazard_sources[1]

    # Move Agent 1 adjacent to (3,2,2) -> wait, first move Agent 0 away so (2,2,2) is free
    env.step_agent(0, 2)  # Agent 0 -> (2,3,2)
    env.step_agent(1, 0)  # Agent 1 -> (2,2,2), now adjacent to (3,2,2)
    # Now Agent 1 avoids (3,2,2) by stepping +Y (or +Z)
    coop_step = env.step_agent(1, 4)
    assert coop_step.cooperation_events == 1
    assert coop_step.external_reward == 4.0  # -1 move + 5 cooperation

    # Stepping back and avoiding the same hazard again must NOT award a second cooperation bonus
    env.step_agent(1, 5)  # back to (2,2,2)
    repeat_step = env.step_agent(1, 4)
    assert repeat_step.cooperation_events == 0
    assert repeat_step.external_reward == -1.0
