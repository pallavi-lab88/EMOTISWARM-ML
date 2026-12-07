"""Multi-agent swarm simulator coordinating 3D GridWorld and RL/emotional agents."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agents.base_agent import BaseAgent
from src.agents.emotional_agent import EmotionalAgent
from src.agents.rational_agent import RationalAgent
from src.emotions.emotion_blending import EmotionBlender
from src.emotions.occ_model import EMOTION_NAMES, OCCEmotionModel
from src.environment.grid_world import GridWorld3D
from src.reinforcement.q_learning import QLearningPolicy, encode_observation_state


@dataclass
class EpisodeSummary:
    """Structured metrics and optional trajectory from one simulated episode."""

    episode_index: int
    agent_category: str
    total_external_reward: float
    mean_agent_external_reward: float
    goal_completion_rate: float
    full_swarm_success: bool
    goals_reached: int
    num_agents: int
    obstacle_collisions: int
    agent_collisions: int
    invalid_moves: int
    danger_encounters: int
    cooperation_events: int
    communication_events: int
    total_steps: int
    successful_agent_steps: List[int]
    swarm_completion_steps: Optional[int]
    post_shift_danger_encounters: int
    post_shift_steps: int
    emotion_counts: Dict[str, int] = field(default_factory=dict)
    emotion_intensity_series: List[Dict[str, float]] = field(default_factory=list)
    agent_emotion_traces: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    trajectory: List[Dict[str, Any]] = field(default_factory=list)


def build_agent_swarm(
    agent_category: str,
    config: Dict[str, Any],
    num_agents: int,
    num_actions: int,
    agent_seed: int = 42,
    blended_pair: Optional[Tuple[str, str]] = None,
    modulation_enabled: bool = True,
) -> List[BaseAgent]:
    """Instantiate a swarm of autonomous agents for the given experimental category.

    Supported agent_category values:
      - 'rational'
      - 'single_emotion'
      - 'blended_emotion'
    """
    ql_cfg = config.get("q_learning", {})
    agents: List[BaseAgent] = []

    for aid in range(num_agents):
        policy = QLearningPolicy(
            num_actions=num_actions,
            learning_rate=float(ql_cfg.get("learning_rate", 0.15)),
            discount_factor=float(ql_cfg.get("discount_factor", 0.95)),
            epsilon_start=float(ql_cfg.get("epsilon_start", 1.0)),
            epsilon_min=float(ql_cfg.get("epsilon_min", 0.05)),
            epsilon_decay=float(ql_cfg.get("epsilon_decay", 0.985)),
            seed=agent_seed + aid * 997,
        )
        actions = list(range(num_actions))

        if agent_category == "rational":
            agents.append(RationalAgent(agent_id=aid, available_actions=actions, policy=policy))
        elif agent_category == "single_emotion":
            emo_model = OCCEmotionModel.from_config(config)
            blender = EmotionBlender.from_config(config, num_actions=num_actions)
            agents.append(
                EmotionalAgent(
                    agent_id=aid,
                    available_actions=actions,
                    policy=policy,
                    emotion_model=emo_model,
                    emotion_blender=blender,
                    emotion_mode="single",
                    modulation_enabled=modulation_enabled,
                )
            )
        elif agent_category == "blended_emotion":
            emo_model = OCCEmotionModel.from_config(config)
            blender = EmotionBlender.from_config(config, num_actions=num_actions)
            agents.append(
                EmotionalAgent(
                    agent_id=aid,
                    available_actions=actions,
                    policy=policy,
                    emotion_model=emo_model,
                    emotion_blender=blender,
                    emotion_mode="blended",
                    blended_pair=blended_pair,
                    modulation_enabled=modulation_enabled,
                )
            )
        else:
            raise ValueError(f"Unknown agent_category: {agent_category}")

    return agents


def save_swarm_policies(agents: List[BaseAgent], path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> None:
    """Save all agents' Q-tables into a single JSON checkpoint file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "num_agents": len(agents),
        "agents": [
            {
                "agent_id": agent.agent_id,
                "agent_type": agent.agent_type,
                "policy": agent.policy.to_dict(),
            }
            for agent in agents
        ],
    }
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def load_swarm_policies(
    path: str | Path,
    agent_category: str,
    config: Dict[str, Any],
    agent_seed: int = 1000,
    blended_pair: Optional[Tuple[str, str]] = None,
    modulation_enabled: bool = True,
) -> List[BaseAgent]:
    """Load saved Q-tables into a freshly constructed agent swarm."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    saved_agents = payload["agents"]
    num_agents = len(saved_agents)
    num_actions = int(saved_agents[0]["policy"]["num_actions"])
    agents = build_agent_swarm(
        agent_category=agent_category,
        config=config,
        num_agents=num_agents,
        num_actions=num_actions,
        agent_seed=agent_seed,
        blended_pair=blended_pair,
        modulation_enabled=modulation_enabled,
    )
    for agent, saved in zip(agents, saved_agents):
        agent.policy = QLearningPolicy.from_dict(saved["policy"], seed=agent_seed + agent.agent_id * 997)
    return agents


class SwarmSimulator:
    """Runs multi-agent training and evaluation episodes in a 3D GridWorld."""

    def __init__(
        self,
        env: GridWorld3D,
        agents: List[BaseAgent],
        agent_category: str = "rational",
    ) -> None:
        if len(agents) != env.num_agents:
            raise ValueError(f"Swarm size ({len(agents)}) must equal env.num_agents ({env.num_agents})")
        self.env = env
        self.agents = agents
        self.agent_category = agent_category

    def _capture_frame(self, step_rewards: Dict[int, float]) -> Dict[str, Any]:
        """Build a visualization frame combining environment snapshot and agent emotion states."""
        snapshot = self.env.get_snapshot()
        agent_states: Dict[int, Dict[str, Any]] = {}
        for agent in self.agents:
            emo = agent.get_emotion_state()
            agent_states[agent.agent_id] = {
                "position": self.env.agent_positions[agent.agent_id],
                "done": self.env.agent_done[agent.agent_id],
                "dominant_emotion": emo["dominant_emotion"],
                "blend_label": emo["blend_label"],
                "intensities": emo["intensities"],
                "step_reward": step_rewards.get(agent.agent_id, 0.0),
                "cumulative_external_reward": sum(agent.external_reward_history),
            }
        snapshot["agents"] = agent_states
        return snapshot

    def run_episode(
        self,
        episode_index: int = 0,
        env_seed: Optional[int] = None,
        regenerate_env: bool = False,
        learn: bool = True,
        epsilon: Optional[float] = None,
        record_trajectory: bool = False,
        record_emotion_trace: bool = True,
    ) -> EpisodeSummary:
        """Execute one full multi-agent episode and collect metrics."""
        observations = self.env.reset(seed=env_seed, regenerate=regenerate_env)
        for agent in self.agents:
            agent.reset_episode(observations[agent.agent_id])

        emotion_counts: Dict[str, int] = {name: 0 for name in EMOTION_NAMES}
        emotion_intensity_series: List[Dict[str, float]] = []
        agent_emotion_traces: Dict[int, List[Dict[str, Any]]] = {a.agent_id: [] for a in self.agents}
        trajectory: List[Dict[str, Any]] = []

        if record_trajectory:
            trajectory.append(self._capture_frame({aid: 0.0 for aid in range(self.env.num_agents)}))

        shift_step = self.env.env_shift_step if self.env.env_shift_step > 0 else None
        post_shift_danger = 0
        post_shift_steps = 0
        completion_step_by_agent: Dict[int, int] = {}

        while not self.env.is_episode_done():
            active_before = {
                agent.agent_id: not self.env.agent_done[agent.agent_id]
                for agent in self.agents
            }
            states_before = {}
            actions: Dict[int, int] = {}

            for agent in self.agents:
                aid = agent.agent_id
                if active_before[aid]:
                    obs = observations[aid]
                    states_before[aid] = encode_observation_state(obs)
                    actions[aid] = agent.select_action(obs, epsilon=epsilon)

            next_observations, outcomes, _ = self.env.step_all(actions)

            step_rewards: Dict[int, float] = {}
            step_intensities = {name: 0.0 for name in EMOTION_NAMES}
            active_count = 0

            for agent in self.agents:
                aid = agent.agent_id
                if active_before[aid]:
                    outcome = outcomes[aid]
                    step_rewards[aid] = outcome.external_reward
                    agent.observe_and_learn(
                        state=states_before[aid],
                        action=actions[aid],
                        outcome=outcome,
                        next_observation=next_observations[aid],
                        learn=learn,
                    )
                    if outcome.reached_goal and aid not in completion_step_by_agent:
                        completion_step_by_agent[aid] = self.env.step_count

                    if shift_step is not None and self.env.step_count > shift_step:
                        if outcome.danger_encounter:
                            post_shift_danger += 1

                    emo_state = agent.get_emotion_state()
                    dom = emo_state["dominant_emotion"]
                    emotion_counts[dom] = emotion_counts.get(dom, 0) + 1
                    for name in EMOTION_NAMES:
                        step_intensities[name] += emo_state["intensities"].get(name, 0.0)
                    active_count += 1

                    if record_emotion_trace:
                        agent_emotion_traces[aid].append(
                            {
                                "step": self.env.step_count,
                                "dominant_emotion": dom,
                                "blend_label": emo_state["blend_label"],
                                **emo_state["intensities"],
                            }
                        )
                else:
                    step_rewards[aid] = 0.0

            if shift_step is not None and self.env.step_count > shift_step:
                post_shift_steps += 1

            if active_count > 0:
                emotion_intensity_series.append(
                    {
                        "step": float(self.env.step_count),
                        **{name: step_intensities[name] / active_count for name in EMOTION_NAMES},
                    }
                )

            observations = next_observations
            if record_trajectory:
                trajectory.append(self._capture_frame(step_rewards))

        if learn:
            for agent in self.agents:
                agent.policy.decay_epsilon()

        total_ext = sum(sum(a.external_reward_history) for a in self.agents)
        mean_ext = total_ext / len(self.agents)
        goals_reached = sum(1 for a in self.agents if a.goal_completed)
        goal_rate = goals_reached / len(self.agents)
        full_success = goals_reached == len(self.agents)

        return EpisodeSummary(
            episode_index=episode_index,
            agent_category=self.agent_category,
            total_external_reward=float(total_ext),
            mean_agent_external_reward=float(mean_ext),
            goal_completion_rate=float(goal_rate),
            full_swarm_success=bool(full_success),
            goals_reached=int(goals_reached),
            num_agents=len(self.agents),
            obstacle_collisions=sum(a.obstacle_collisions for a in self.agents),
            agent_collisions=sum(a.agent_collisions for a in self.agents),
            invalid_moves=sum(a.invalid_moves for a in self.agents),
            danger_encounters=sum(a.danger_encounters for a in self.agents),
            cooperation_events=int(self.env.cooperation_count),
            communication_events=int(self.env.communication_count),
            total_steps=int(self.env.step_count),
            successful_agent_steps=list(completion_step_by_agent.values()),
            swarm_completion_steps=int(self.env.step_count) if full_success else None,
            post_shift_danger_encounters=int(post_shift_danger),
            post_shift_steps=int(post_shift_steps),
            emotion_counts=emotion_counts,
            emotion_intensity_series=emotion_intensity_series,
            agent_emotion_traces=agent_emotion_traces if record_emotion_trace else {},
            trajectory=trajectory,
        )
