"""Configurable 3D Grid World environment for multi-agent reinforcement learning."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


Position3D = Tuple[int, int, int]

ACTION_DELTAS: Dict[int, Position3D] = {
    0: (1, 0, 0),    # +X
    1: (-1, 0, 0),   # -X
    2: (0, 1, 0),    # +Y
    3: (0, -1, 0),   # -Y
    4: (0, 0, 1),    # +Z
    5: (0, 0, -1),   # -Z
    6: (0, 0, 0),    # STAY (optional)
}

ACTION_NAMES: Dict[int, str] = {
    0: "+X",
    1: "-X",
    2: "+Y",
    3: "-Y",
    4: "+Z",
    5: "-Z",
    6: "STAY",
}

CARDINAL_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)

# Cell status codes in local 6-direction observation
CELL_FREE = 0
CELL_BLOCKED = 1
CELL_DANGER = 2


@dataclass
class StepOutcome:
    """Detailed outcome for a single agent's step."""

    reward: float
    external_reward: float
    shaping_reward: float
    done: bool
    reached_goal: bool
    invalid_move: bool
    obstacle_collision: bool
    agent_collision: bool
    danger_encounter: bool
    cooperation_events: int
    moved: bool
    previous_position: Position3D
    new_position: Position3D
    distance_delta: int


@dataclass
class EnvironmentLayout:
    """Serializable snapshot of a generated 3D grid layout."""

    grid_size: Position3D
    starts: Dict[int, Position3D]
    goals: Dict[int, Position3D]
    static_obstacles: Set[Position3D] = field(default_factory=set)
    initial_dynamic_obstacles: List[Position3D] = field(default_factory=list)
    danger_zones: Set[Position3D] = field(default_factory=set)
    safe_regions: Set[Position3D] = field(default_factory=set)


class GridWorld3D:
    """Three-dimensional multi-agent grid world with static/dynamic hazards and cooperation."""

    def __init__(
        self,
        grid_size: Tuple[int, int, int] = (10, 10, 10),
        num_agents: int = 4,
        num_static_obstacles: int = 45,
        num_dynamic_obstacles: int = 4,
        num_danger_zones: int = 25,
        num_safe_regions: int = 10,
        dynamic_update_interval: int = 5,
        env_shift_step: int = 25,
        max_steps_per_episode: int = 80,
        allow_stay_action: bool = True,
        communication_radius: int = 2,
        sensor_radius: int = 2,
        rewards: Optional[Dict[str, float]] = None,
        seed: Optional[int] = 42,
    ) -> None:
        self.grid_size: Position3D = (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
        if any(dim < 3 for dim in self.grid_size):
            raise ValueError(f"All grid dimensions must be >= 3, got {self.grid_size}")
        if num_agents < 1:
            raise ValueError(f"num_agents must be >= 1, got {num_agents}")

        total_cells = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        if num_agents * 2 > total_cells:
            raise ValueError("Grid is too small to hold distinct starts and goals for all agents.")

        self.num_agents = int(num_agents)
        self.num_static_obstacles = int(num_static_obstacles)
        self.num_dynamic_obstacles = int(num_dynamic_obstacles)
        self.num_danger_zones = int(num_danger_zones)
        self.num_safe_regions = int(num_safe_regions)
        self.dynamic_update_interval = max(1, int(dynamic_update_interval))
        self.env_shift_step = int(env_shift_step)
        self.max_steps_per_episode = int(max_steps_per_episode)
        self.allow_stay_action = bool(allow_stay_action)
        self.communication_radius = max(1, int(communication_radius))
        self.sensor_radius = max(1, int(sensor_radius))

        default_rewards = {
            "goal_reached": 100.0,
            "movement_cost": -1.0,
            "invalid_movement": -5.0,
            "obstacle_collision": -10.0,
            "agent_collision": -10.0,
            "danger_encounter": -20.0,
            "cooperation_bonus": 5.0,
            "progress_shaping_weight": 0.0,
        }
        self.rewards: Dict[str, float] = {**default_rewards, **(rewards or {})}

        self.available_actions: List[int] = list(CARDINAL_ACTIONS) + ([6] if self.allow_stay_action else [])
        self.num_actions: int = len(self.available_actions)

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.layout: EnvironmentLayout = self._generate_layout()
        self.agent_positions: Dict[int, Position3D] = {}
        self.agent_done: Dict[int, bool] = {}
        self.dynamic_obstacles: List[Position3D] = []
        self.danger_zones: Set[Position3D] = set()
        self.step_count: int = 0
        self.env_shifted_flag: bool = False

        # Communication & cooperation tracking per episode
        self.known_hazards: Dict[int, Set[Position3D]] = {}
        self.shared_hazard_sources: Dict[int, Dict[Position3D, int]] = {}
        self.rewarded_cooperations: Set[Tuple[int, int, Position3D]] = set()
        self.communication_count: int = 0
        self.cooperation_count: int = 0

        self.reset(regenerate=False)

    @classmethod
    def from_config(cls, config: Dict[str, Any], seed: Optional[int] = None) -> "GridWorld3D":
        """Construct a GridWorld3D instance from a configuration dictionary."""
        env_cfg = config["environment"]
        reward_cfg = config.get("rewards", {})
        resolved_seed = seed if seed is not None else config.get("experiment", {}).get("train_seed", 42)
        return cls(
            grid_size=tuple(env_cfg["grid_size"]),
            num_agents=env_cfg["num_agents"],
            num_static_obstacles=env_cfg["num_static_obstacles"],
            num_dynamic_obstacles=env_cfg["num_dynamic_obstacles"],
            num_danger_zones=env_cfg["num_danger_zones"],
            num_safe_regions=env_cfg.get("num_safe_regions", 10),
            dynamic_update_interval=env_cfg.get("dynamic_update_interval", 5),
            env_shift_step=env_cfg.get("env_shift_step", 25),
            max_steps_per_episode=env_cfg["max_steps_per_episode"],
            allow_stay_action=env_cfg.get("allow_stay_action", True),
            communication_radius=env_cfg.get("communication_radius", 2),
            sensor_radius=env_cfg.get("sensor_radius", 2),
            rewards=reward_cfg,
            seed=resolved_seed,
        )

    def in_bounds(self, pos: Position3D) -> bool:
        """Return True if pos lies inside grid boundaries."""
        x, y, z = pos
        return 0 <= x < self.grid_size[0] and 0 <= y < self.grid_size[1] and 0 <= z < self.grid_size[2]

    @staticmethod
    def manhattan_distance(a: Position3D, b: Position3D) -> int:
        """Compute 3D Manhattan distance between two grid positions."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

    def is_obstacle(self, pos: Position3D) -> bool:
        """Return True if pos is occupied by a static or dynamic obstacle."""
        return pos in self.layout.static_obstacles or pos in self.dynamic_obstacles

    def is_danger(self, pos: Position3D) -> bool:
        """Return True if pos is currently a danger zone."""
        return pos in self.danger_zones

    def is_valid_position(self, pos: Position3D, ignore_agent_id: Optional[int] = None) -> bool:
        """Return True if pos is inside bounds, free of obstacles, and unoccupied by active agents."""
        if not self.in_bounds(pos):
            return False
        if self.is_obstacle(pos):
            return False
        for aid, apos in self.agent_positions.items():
            if aid != ignore_agent_id and not self.agent_done.get(aid, False) and apos == pos:
                return False
        return True

    def _neighbors(self, pos: Position3D) -> List[Position3D]:
        """Return in-bounds 6-connected neighbors of pos."""
        result: List[Position3D] = []
        for action in CARDINAL_ACTIONS:
            dx, dy, dz = ACTION_DELTAS[action]
            nxt = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            if self.in_bounds(nxt):
                result.append(nxt)
        return result

    def has_path(self, start: Position3D, goal: Position3D, blocked: Set[Position3D]) -> bool:
        """Check via 3D BFS whether goal is reachable from start avoiding blocked cells."""
        if start in blocked or goal in blocked:
            return False
        if start == goal:
            return True
        visited: Set[Position3D] = {start}
        queue: deque[Position3D] = deque([start])
        while queue:
            curr = queue.popleft()
            for nxt in self._neighbors(curr):
                if nxt == goal:
                    return True
                if nxt not in visited and nxt not in blocked:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def _all_goals_reachable(self, starts: Dict[int, Position3D], goals: Dict[int, Position3D], blocked: Set[Position3D]) -> bool:
        """Verify every agent has at least one passable path from start to its goal."""
        return all(self.has_path(starts[aid], goals[aid], blocked) for aid in starts)

    def _sample_free_cell(self, excluded: Set[Position3D]) -> Optional[Position3D]:
        """Sample a random grid cell not in excluded, or return None if grid is saturated."""
        nx, ny, nz = self.grid_size
        total = nx * ny * nz
        if len(excluded) >= total:
            return None

        # Fast rejection sampling first, fallback to enumeration
        for _ in range(200):
            candidate = (
                int(self.rng.integers(0, nx)),
                int(self.rng.integers(0, ny)),
                int(self.rng.integers(0, nz)),
            )
            if candidate not in excluded:
                return candidate

        all_cells = [
            (x, y, z)
            for x in range(nx)
            for y in range(ny)
            for z in range(nz)
            if (x, y, z) not in excluded
        ]
        if not all_cells:
            return None
        idx = int(self.rng.integers(0, len(all_cells)))
        return all_cells[idx]

    def _generate_layout(self) -> EnvironmentLayout:
        """Generate a valid, reachable 3D grid layout using the environment RNG."""
        nx, ny, nz = self.grid_size
        min_sep = max(2, (nx + ny + nz) // 6)
        occupied: Set[Position3D] = set()
        starts: Dict[int, Position3D] = {}
        goals: Dict[int, Position3D] = {}

        for aid in range(self.num_agents):
            start = self._sample_free_cell(occupied)
            if start is None:
                raise RuntimeError("Failed to place agent start positions.")
            occupied.add(start)
            starts[aid] = start

            goal = None
            for _ in range(150):
                cand = self._sample_free_cell(occupied)
                if cand is not None and self.manhattan_distance(start, cand) >= min_sep:
                    goal = cand
                    break
            if goal is None:
                goal = self._sample_free_cell(occupied)
            if goal is None:
                raise RuntimeError("Failed to place agent goal positions.")
            occupied.add(goal)
            goals[aid] = goal

        reserved = set(starts.values()) | set(goals.values())

        # Safe regions
        safe_regions: Set[Position3D] = set()
        for _ in range(self.num_safe_regions):
            cell = self._sample_free_cell(reserved | safe_regions)
            if cell is not None:
                safe_regions.add(cell)

        # Static obstacles with strict reachability preservation.
        # Fast path: sample batch first and verify reachability once; fall back to incremental checks if needed.
        static_obstacles: Set[Position3D] = set()
        batch_attempts = 0
        while batch_attempts < 5:
            batch_attempts += 1
            trial_obstacles: Set[Position3D] = set()
            for _ in range(self.num_static_obstacles):
                cand = self._sample_free_cell(reserved | safe_regions | trial_obstacles)
                if cand is None:
                    break
                trial_obstacles.add(cand)
            if self._all_goals_reachable(starts, goals, trial_obstacles):
                static_obstacles = trial_obstacles
                break

        if not static_obstacles and self.num_static_obstacles > 0:
            attempts = 0
            max_attempts = max(200, self.num_static_obstacles * 12)
            while len(static_obstacles) < self.num_static_obstacles and attempts < max_attempts:
                attempts += 1
                cand = self._sample_free_cell(reserved | safe_regions | static_obstacles)
                if cand is None:
                    break
                candidate_set = static_obstacles | {cand}
                if self._all_goals_reachable(starts, goals, candidate_set):
                    static_obstacles.add(cand)

        # Danger zones (fast batch check for danger-free path first, fallback to incremental)
        danger_zones: Set[Position3D] = set()
        trial_dangers: Set[Position3D] = set()
        for _ in range(self.num_danger_zones):
            cand = self._sample_free_cell(reserved | safe_regions | static_obstacles | trial_dangers)
            if cand is None:
                break
            trial_dangers.add(cand)
        if self._all_goals_reachable(starts, goals, static_obstacles | trial_dangers):
            danger_zones = trial_dangers
        else:
            attempts = 0
            max_danger_attempts = max(150, self.num_danger_zones * 10)
            while len(danger_zones) < self.num_danger_zones and attempts < max_danger_attempts:
                attempts += 1
                cand = self._sample_free_cell(reserved | safe_regions | static_obstacles | danger_zones)
                if cand is None:
                    break
                if self._all_goals_reachable(starts, goals, static_obstacles | danger_zones | {cand}):
                    danger_zones.add(cand)
                elif len(danger_zones) < self.num_danger_zones // 2:
                    danger_zones.add(cand)

        # Dynamic obstacles
        dynamic_obstacles: List[Position3D] = []
        blocked_for_dyn = reserved | safe_regions | static_obstacles | danger_zones
        for _ in range(self.num_dynamic_obstacles):
            cand = self._sample_free_cell(blocked_for_dyn | set(dynamic_obstacles))
            if cand is not None:
                dynamic_obstacles.append(cand)

        return EnvironmentLayout(
            grid_size=self.grid_size,
            starts=starts,
            goals=goals,
            static_obstacles=static_obstacles,
            initial_dynamic_obstacles=dynamic_obstacles,
            danger_zones=danger_zones,
            safe_regions=safe_regions,
        )

    def reset(self, seed: Optional[int] = None, regenerate: bool = False) -> Dict[int, Dict[str, Any]]:
        """Reset episode state, optionally regenerating the environment layout from seed."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
            if regenerate:
                self.layout = self._generate_layout()
        elif regenerate:
            self.layout = self._generate_layout()

        self.agent_positions = dict(self.layout.starts)
        self.agent_done = {aid: False for aid in range(self.num_agents)}
        self.dynamic_obstacles = list(self.layout.initial_dynamic_obstacles)
        self.danger_zones = set(self.layout.danger_zones)
        self.step_count = 0
        self.env_shifted_flag = False

        self.known_hazards = {aid: set() for aid in range(self.num_agents)}
        self.shared_hazard_sources = {aid: {} for aid in range(self.num_agents)}
        self.rewarded_cooperations = set()
        self.communication_count = 0
        self.cooperation_count = 0

        self._update_local_sensor_memory()
        return {aid: self.get_observation(aid) for aid in range(self.num_agents)}

    def _sensed_hazards(self, pos: Position3D) -> Set[Position3D]:
        """Return hazard cells (danger zones and dynamic obstacles) within sensor_radius of pos."""
        hazards: Set[Position3D] = set()
        for dz in self.danger_zones:
            if self.manhattan_distance(pos, dz) <= self.sensor_radius:
                hazards.add(dz)
        for dyn in self.dynamic_obstacles:
            if self.manhattan_distance(pos, dyn) <= self.sensor_radius:
                hazards.add(dyn)
        return hazards

    def _update_local_sensor_memory(self) -> None:
        """Update each active agent's locally sensed hazards and perform neighbor communication."""
        for aid in range(self.num_agents):
            if self.agent_done[aid]:
                continue
            sensed = self._sensed_hazards(self.agent_positions[aid])
            self.known_hazards[aid].update(sensed)

        # Exchange novel hazard observations between agents within communication_radius
        for a_id in range(self.num_agents):
            if self.agent_done[a_id]:
                continue
            pos_a = self.agent_positions[a_id]
            sensed_a = self._sensed_hazards(pos_a)
            for b_id in range(self.num_agents):
                if a_id == b_id or self.agent_done[b_id]:
                    continue
                pos_b = self.agent_positions[b_id]
                if self.manhattan_distance(pos_a, pos_b) <= self.communication_radius:
                    novel_for_b = sensed_a - self.known_hazards[b_id]
                    if novel_for_b:
                        self.communication_count += len(novel_for_b)
                        for hazard_pos in novel_for_b:
                            self.known_hazards[b_id].add(hazard_pos)
                            self.shared_hazard_sources[b_id][hazard_pos] = a_id

    def get_observation(self, agent_id: int) -> Dict[str, Any]:
        """Build a standardized local observation dictionary for agent_id."""
        if agent_id not in self.agent_positions:
            raise KeyError(f"Unknown agent_id: {agent_id}")

        pos = self.agent_positions[agent_id]
        goal = self.layout.goals[agent_id]
        dx = goal[0] - pos[0]
        dy = goal[1] - pos[1]
        dz = goal[2] - pos[2]
        goal_direction = (
            1 if dx > 0 else (-1 if dx < 0 else 0),
            1 if dy > 0 else (-1 if dy < 0 else 0),
            1 if dz > 0 else (-1 if dz < 0 else 0),
        )

        neighbor_status: List[int] = []
        active_other_positions = {
            apos for aid, apos in self.agent_positions.items() if aid != agent_id and not self.agent_done[aid]
        }
        for action in CARDINAL_ACTIONS:
            adx, ady, adz = ACTION_DELTAS[action]
            nxt = (pos[0] + adx, pos[1] + ady, pos[2] + adz)
            if not self.in_bounds(nxt) or self.is_obstacle(nxt) or nxt in active_other_positions:
                neighbor_status.append(CELL_BLOCKED)
            elif self.is_danger(nxt):
                neighbor_status.append(CELL_DANGER)
            else:
                neighbor_status.append(CELL_FREE)

        nearby_agents: List[Tuple[int, Position3D, int]] = []
        for other_id, other_pos in self.agent_positions.items():
            if other_id != agent_id and not self.agent_done[other_id]:
                dist = self.manhattan_distance(pos, other_pos)
                if dist <= self.communication_radius:
                    nearby_agents.append((other_id, other_pos, dist))

        nearby_danger_count = 0
        for h in self.known_hazards[agent_id]:
            if h in self.danger_zones and self.manhattan_distance(pos, h) <= self.sensor_radius + 1:
                nearby_danger_count += 1

        nearby_obstacle_count = sum(
            1
            for obs in (self.layout.static_obstacles | set(self.dynamic_obstacles))
            if self.manhattan_distance(pos, obs) <= self.sensor_radius
        )

        shared_adjacent_hazards = {
            h
            for h in self.shared_hazard_sources[agent_id]
            if self.manhattan_distance(pos, h) == 1
        }

        return {
            "agent_id": agent_id,
            "position": pos,
            "goal": goal,
            "step_count": self.step_count,
            "done": self.agent_done[agent_id],
            "goal_direction": goal_direction,
            "manhattan_to_goal": self.manhattan_distance(pos, goal),
            "neighbor_6_status": tuple(neighbor_status),
            "nearby_danger_count": nearby_danger_count,
            "nearby_obstacle_count": nearby_obstacle_count,
            "nearby_agents": nearby_agents,
            "shared_adjacent_hazards": shared_adjacent_hazards,
            "in_danger_zone": pos in self.danger_zones,
            "in_safe_region": pos in self.layout.safe_regions,
            "env_changed": self.env_shifted_flag,
        }

    def step_agent(self, agent_id: int, action: int) -> StepOutcome:
        """Execute a single agent action, resolve collisions/hazards, and compute reward."""
        if action not in self.available_actions:
            raise ValueError(f"Invalid action {action}; available={self.available_actions}")

        prev_pos = self.agent_positions[agent_id]
        goal = self.layout.goals[agent_id]

        if self.agent_done[agent_id]:
            return StepOutcome(
                reward=0.0,
                external_reward=0.0,
                shaping_reward=0.0,
                done=True,
                reached_goal=True,
                invalid_move=False,
                obstacle_collision=False,
                agent_collision=False,
                danger_encounter=False,
                cooperation_events=0,
                moved=False,
                previous_position=prev_pos,
                new_position=prev_pos,
                distance_delta=0,
            )

        dx, dy, dz = ACTION_DELTAS[action]
        target = (prev_pos[0] + dx, prev_pos[1] + dy, prev_pos[2] + dz)

        invalid_move = False
        obstacle_collision = False
        agent_collision = False
        danger_encounter = False
        reached_goal = False
        moved = False

        active_others = {
            aid: apos for aid, apos in self.agent_positions.items() if aid != agent_id and not self.agent_done[aid]
        }

        if action == 6:  # STAY
            new_pos = prev_pos
            external_reward = float(self.rewards["movement_cost"])
        elif not self.in_bounds(target):
            invalid_move = True
            new_pos = prev_pos
            external_reward = float(self.rewards["invalid_movement"])
        elif self.is_obstacle(target):
            obstacle_collision = True
            new_pos = prev_pos
            external_reward = float(self.rewards["obstacle_collision"])
        elif target in active_others.values():
            agent_collision = True
            new_pos = prev_pos
            external_reward = float(self.rewards["agent_collision"])
        else:
            new_pos = target
            moved = True
            self.agent_positions[agent_id] = new_pos
            external_reward = float(self.rewards["movement_cost"])

            if new_pos in self.danger_zones:
                danger_encounter = True
                external_reward += float(self.rewards["danger_encounter"])

            if new_pos == goal:
                reached_goal = True
                self.agent_done[agent_id] = True
                external_reward += float(self.rewards["goal_reached"])

        # Genuine cooperation check: if a neighbor previously shared an adjacent hazard and this agent
        # safely avoided stepping onto it (without invalid/collision), reward once per (sharer, receiver, hazard).
        cooperation_events = 0
        if not invalid_move and not obstacle_collision and not agent_collision and not danger_encounter:
            for hazard_pos, sharer_id in list(self.shared_hazard_sources[agent_id].items()):
                if self.manhattan_distance(prev_pos, hazard_pos) == 1 and new_pos != hazard_pos:
                    coop_key = (sharer_id, agent_id, hazard_pos)
                    if coop_key not in self.rewarded_cooperations:
                        self.rewarded_cooperations.add(coop_key)
                        cooperation_events += 1
                        self.cooperation_count += 1
                        external_reward += float(self.rewards["cooperation_bonus"])

        prev_dist = self.manhattan_distance(prev_pos, goal)
        new_dist = self.manhattan_distance(new_pos, goal)
        dist_delta = prev_dist - new_dist

        shaping_weight = float(self.rewards.get("progress_shaping_weight", 0.0))
        shaping_reward = shaping_weight * float(dist_delta) if shaping_weight != 0.0 else 0.0
        total_reward = external_reward + shaping_reward

        return StepOutcome(
            reward=total_reward,
            external_reward=external_reward,
            shaping_reward=shaping_reward,
            done=self.agent_done[agent_id],
            reached_goal=reached_goal,
            invalid_move=invalid_move,
            obstacle_collision=obstacle_collision,
            agent_collision=agent_collision,
            danger_encounter=danger_encounter,
            cooperation_events=cooperation_events,
            moved=moved,
            previous_position=prev_pos,
            new_position=new_pos,
            distance_delta=dist_delta,
        )

    def _update_dynamic_obstacles(self) -> None:
        """Move dynamic obstacles to valid neighboring free cells."""
        reserved = (
            set(self.layout.starts.values())
            | set(self.layout.goals.values())
            | self.layout.safe_regions
            | self.layout.static_obstacles
            | {pos for aid, pos in self.agent_positions.items() if not self.agent_done[aid]}
        )
        updated: List[Position3D] = []
        occupied_dyn = set(self.dynamic_obstacles)
        for idx, dyn_pos in enumerate(self.dynamic_obstacles):
            occupied_dyn.discard(dyn_pos)
            candidates = [
                n
                for n in self._neighbors(dyn_pos)
                if n not in reserved and n not in occupied_dyn
            ]
            if candidates:
                chosen = candidates[int(self.rng.integers(0, len(candidates)))]
                updated.append(chosen)
                occupied_dyn.add(chosen)
            else:
                updated.append(dyn_pos)
                occupied_dyn.add(dyn_pos)
        self.dynamic_obstacles = updated

    def _apply_environmental_shift(self) -> None:
        """Trigger a controlled mid-episode shift of a subset of danger zones while keeping goals reachable."""
        if not self.danger_zones:
            return
        num_to_shift = max(1, len(self.danger_zones) // 4)
        current_list = sorted(self.danger_zones)
        indices = self.rng.choice(len(current_list), size=min(num_to_shift, len(current_list)), replace=False)
        for idx in indices:
            self.danger_zones.discard(current_list[int(idx)])

        reserved = (
            set(self.layout.starts.values())
            | set(self.layout.goals.values())
            | self.layout.safe_regions
            | self.layout.static_obstacles
            | set(self.dynamic_obstacles)
            | {pos for aid, pos in self.agent_positions.items() if not self.agent_done[aid]}
        )
        added = 0
        attempts = 0
        while added < num_to_shift and attempts < num_to_shift * 15:
            attempts += 1
            cand = self._sample_free_cell(reserved | self.danger_zones)
            if cand is not None:
                self.danger_zones.add(cand)
                added += 1
        self.env_shifted_flag = True

    def advance_environment_tick(self) -> None:
        """Advance step counter, update dynamic hazards, and refresh agent sensor memory."""
        self.step_count += 1
        self.env_shifted_flag = False

        if self.dynamic_obstacles and self.step_count % self.dynamic_update_interval == 0:
            self._update_dynamic_obstacles()

        if self.env_shift_step > 0 and self.step_count == self.env_shift_step:
            self._apply_environmental_shift()

        self._update_local_sensor_memory()

    def step_all(self, actions: Dict[int, int]) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, StepOutcome], bool]:
        """Step all active agents in deterministic ID order and advance the environment tick."""
        outcomes: Dict[int, StepOutcome] = {}
        for aid in range(self.num_agents):
            action = actions.get(aid, 6 if self.allow_stay_action else 0)
            outcomes[aid] = self.step_agent(aid, action)

        self.advance_environment_tick()
        observations = {aid: self.get_observation(aid) for aid in range(self.num_agents)}
        episode_done = self.is_episode_done()
        return observations, outcomes, episode_done

    def is_episode_done(self) -> bool:
        """Return True if all agents reached their goals or max_steps_per_episode was reached."""
        return all(self.agent_done.values()) or self.step_count >= self.max_steps_per_episode

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a serializable snapshot of the grid state for 3D visualization."""
        return {
            "step": self.step_count,
            "grid_size": self.grid_size,
            "agent_positions": dict(self.agent_positions),
            "agent_done": dict(self.agent_done),
            "starts": dict(self.layout.starts),
            "goals": dict(self.layout.goals),
            "static_obstacles": sorted(self.layout.static_obstacles),
            "dynamic_obstacles": list(self.dynamic_obstacles),
            "danger_zones": sorted(self.danger_zones),
            "safe_regions": sorted(self.layout.safe_regions),
            "env_shifted": self.env_shifted_flag,
            "communication_count": self.communication_count,
            "cooperation_count": self.cooperation_count,
        }
