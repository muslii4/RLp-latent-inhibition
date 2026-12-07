# Import standard library packages.
import math

# Import third-party packages.
import numpy as np

# Import local packages.
from src.agents.qlearning import QLearningAgent


def test_state_encodes_observation():
    agent = QLearningAgent(width=8, height=8, seed=0)
    observation = np.array(
        [1 / 8, 2 / 8, 3 / 8, 4 / 8, 0, 1, 0, 0, 1, 0], dtype=np.float32
    )

    assert agent.state(observation) == (1, 2, 1, 1, 3, 4, 0)


def test_update_matches_td_rule():
    agent = QLearningAgent(learning_rate=0.5, discount=0.9, seed=0)
    state, next_state = (0, 0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0, 0)
    agent.q[next_state][1] = 2.0

    td_error = agent.update(state, 0, 1.0, next_state, terminated=False)

    assert math.isclose(td_error, 2.8)
    assert math.isclose(agent.q[state][0], 1.4)


def test_terminated_update_does_not_bootstrap():
    agent = QLearningAgent(learning_rate=0.5, discount=0.9, seed=0)
    state, next_state = (0,), (1,)
    agent.q[next_state][0] = 100.0

    td_error = agent.update(state, 0, 1.0, next_state, terminated=True)

    assert math.isclose(td_error, 1.0)
    assert math.isclose(agent.q[state][0], 0.5)


def test_greedy_prediction_uses_best_action():
    agent = QLearningAgent(actions=[0, 2, 5], seed=0)
    observation = np.zeros(10, dtype=np.float32)
    state = agent.state(observation)
    agent.q[state] = np.array([0.0, 3.0, 1.0])

    assert int(agent.predict(observation, deterministic=True)) == 2


def test_epsilon_decays_to_minimum():
    agent = QLearningAgent(epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.1, seed=0)

    agent.decay_epsilon()
    assert math.isclose(agent.epsilon, 0.1)

    agent.decay_epsilon()
    assert math.isclose(agent.epsilon, 0.05)


def test_save_and_load_round_trip(tmp_path):
    agent = QLearningAgent(seed=0)
    state = (1, 2, 3, 4, 5, 6, 7)
    agent.q[state] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    path = tmp_path / "q.pkl"

    agent.save(path)

    loaded = QLearningAgent(seed=1)
    loaded.load(path)
    np.testing.assert_array_equal(loaded.q[state], agent.q[state])
