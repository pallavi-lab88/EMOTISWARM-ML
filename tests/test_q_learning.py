"""Unit tests for tabular Q-Learning update rules, terminal handling, and persistence."""

import numpy as np

from src.reinforcement.q_learning import QLearningPolicy


def test_q_learning_standard_update():
    policy = QLearningPolicy(
        num_actions=7,
        learning_rate=0.5,
        discount_factor=0.9,
        epsilon_start=0.0,
        epsilon_min=0.0,
        seed=42,
    )
    s = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    s_next = (0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    policy.q_table[s_next] = np.array([2.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Q(s, 0) = 0 + 0.5 * (-1 + 0.9 * 10 - 0) = 0.5 * 8 = 4.0
    td = policy.update(state=s, action=0, reward=-1.0, next_state=s_next, done=False)
    assert np.isclose(td, 8.0)
    assert np.isclose(policy.get_q_values(s)[0], 4.0)


def test_q_learning_terminal_no_bootstrap():
    policy = QLearningPolicy(
        num_actions=7,
        learning_rate=0.5,
        discount_factor=0.95,
        epsilon_start=0.0,
        epsilon_min=0.0,
        seed=42,
    )
    s = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    s_next = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    # Give s_next large Q values; terminal update must ignore them
    policy.q_table[s_next] = np.full(7, 500.0)

    policy.update(state=s, action=0, reward=99.0, next_state=s_next, done=True)
    assert np.isclose(policy.get_q_values(s)[0], 49.5)


def test_epsilon_decay_and_save_load(tmp_path):
    policy = QLearningPolicy(
        num_actions=7,
        learning_rate=0.2,
        discount_factor=0.9,
        epsilon_start=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.5,
        seed=7,
    )
    assert np.isclose(policy.decay_epsilon(), 0.5)
    assert np.isclose(policy.decay_epsilon(), 0.25)
    for _ in range(5):
        policy.decay_epsilon()
    assert np.isclose(policy.epsilon, 0.1)

    state = (1, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0)
    policy.update(state, action=2, reward=10.0, next_state=state, done=True)

    ckpt = tmp_path / "policy.json"
    policy.save(ckpt)
    loaded = QLearningPolicy.load(ckpt, seed=7)
    assert np.allclose(loaded.get_q_values(state), policy.get_q_values(state))
    assert np.isclose(loaded.epsilon, policy.epsilon)
