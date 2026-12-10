# Import standard library packages.
from pathlib import Path

# Import third-party packages.
import numpy as np

# Import local packages.
from src.agents.linear import LinearQAgent
from src.features import RoomLinearFeatures


def make_observation(
    agent_pos: tuple[int, int] = (1, 1),
    key_pos: tuple[int, int] = (3, 2),
    direction: int = 0,
    carrying: bool = False,
    door_open: bool = False,
    width: int = 8,
    height: int = 8,
) -> np.ndarray:
    """
    Build a normalized KeyRoomObservation for feature-encoder tests.

    Args:
        agent_pos (tuple[int, int]): Agent grid position.
        key_pos (tuple[int, int]): Key grid position. Use (0, 0) when absent.
        direction (int): Agent direction, from 0 to 3.
        carrying (bool): Whether the agent is carrying the key.
        door_open (bool): Whether the door is open.
        width (int): Environment width.
        height (int): Environment height.

    Returns:
        np.ndarray: A 10-dimensional normalized observation.
    """
    observation = np.zeros(10, dtype=np.float32)
    observation[0:2] = (
        agent_pos[0] / width,
        agent_pos[1] / height,
    )
    observation[2:4] = (
        key_pos[0] / width,
        key_pos[1] / height,
    )
    observation[4 + direction] = 1.0
    observation[8] = float(carrying)
    observation[9] = float(door_open)
    return observation


def test_linear_features_have_two_active_indices() -> None:
    """
    Verify that each room observation activates exactly two features.

    Checks the feature-vector representation for valid dimensions, integer
    indices, and distinct active features.

    Returns:
        None: This test raises an assertion error if the encoding is invalid.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    features = encoder(make_observation())

    assert features.shape == (2,)
    assert np.issubdtype(features.dtype, np.integer)
    assert features[0] != features[1]
    assert np.all(features >= 0)
    assert np.all(features < encoder.size)
    assert encoder.n_active == 2


def test_pose_feature_changes_with_agent_position() -> None:
    """
    Verify that the pose feature represents the agent's absolute position.

    Keeps direction, stage, and relative key position fixed while moving the
    agent to another grid cell.

    Returns:
        None: This test raises an assertion error if the pose is unchanged.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    first = encoder(make_observation(agent_pos=(1, 1), key_pos=(3, 2)))
    second = encoder(make_observation(agent_pos=(2, 1), key_pos=(4, 2)))

    assert first[0] != second[0]


def test_pose_feature_changes_with_direction_and_stage() -> None:
    """
    Verify that direction, carrying status, and door state affect the pose.

    Encodes observations that differ in one pose component at a time.

    Returns:
        None: This test raises an assertion error if a pose component is ignored.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    baseline = encoder(make_observation())
    turned = encoder(make_observation(direction=1))
    carrying = encoder(make_observation(carrying=True))
    door_open = encoder(make_observation(door_open=True))

    assert baseline[0] != turned[0]
    assert baseline[0] != carrying[0]
    assert baseline[0] != door_open[0]


def test_relative_key_feature_is_shared_across_absolute_positions() -> None:
    """
    Verify that the relative-key feature is independent of absolute position.

    Moves both the agent and key by the same offset, preserving their relative
    displacement, direction, and stage.

    Returns:
        None: This test raises an assertion error if equivalent relative
            configurations receive different key features.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    first = encoder(make_observation(agent_pos=(1, 1), key_pos=(3, 2)))
    second = encoder(make_observation(agent_pos=(2, 2), key_pos=(4, 3)))

    assert first[0] != second[0]
    assert first[1] == second[1]


def test_relative_key_feature_changes_with_key_position() -> None:
    """
    Verify that changing the key's relative position changes its feature.

    Keeps the agent pose fixed and moves the key to a different grid cell.

    Returns:
        None: This test raises an assertion error if the key feature is unchanged.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    first = encoder(make_observation(key_pos=(3, 2)))
    second = encoder(make_observation(key_pos=(4, 2)))

    assert first[1] != second[1]


def test_absent_and_carried_key_share_no_key_feature() -> None:
    """
    Verify that an absent or carried key uses the no-key-visible feature.

    The encoder treats key position (0, 0) as the sentinel for a key that is
    absent or already carried.

    Returns:
        None: This test raises an assertion error if the sentinel differs.
    """
    encoder = RoomLinearFeatures(width=8, height=8)
    absent = encoder(make_observation(key_pos=(0, 0)))
    carried = encoder(make_observation(key_pos=(0, 0), carrying=True))
    relative_position_absent = (absent[1] - encoder.n_pose) // 16
    relative_position_carried = (carried[1] - encoder.n_pose) // 16

    assert relative_position_absent == relative_position_carried


def test_linear_q_values_sum_weights_for_active_features() -> None:
    """
    Verify that LinearQAgent calculates Q-values from active feature weights.

    Assigns known weights to the two active features and checks the resulting
    value for every action.

    Returns:
        None: This test raises an assertion error if the Q-values are incorrect.
    """
    agent = LinearQAgent(seed=0)
    state = agent.state(make_observation())

    agent.weights[0, state] = [1.5, 2.0]
    agent.weights[1, state] = [-1.0, 0.5]

    np.testing.assert_allclose(agent.values(state)[:2], [3.5, -0.5])


def test_linear_q_update_uses_terminal_td_error() -> None:
    """
    Verify that a terminal Q-learning update changes only the chosen action.

    With zero initial weights and a terminal reward of one, the TD error is
    one. The update divides the learning rate by the number of active features.

    Returns:
        None: This test raises an assertion error if the TD error or weights
            differ from the expected values.
    """
    agent = LinearQAgent(learning_rate=1.0, epsilon=0.0, seed=0)
    state = agent.state(make_observation())

    td_error = agent.update(
        state,
        action_index=0,
        reward=1.0,
        next_state=state,
        terminated=True,
    )

    assert td_error == 1.0
    np.testing.assert_allclose(agent.weights[0, state], [0.5, 0.5])
    np.testing.assert_allclose(agent.weights[1], 0.0)
    assert agent.values(state)[0] == 1.0


def test_linear_q_update_bootstraps_from_next_state() -> None:
    """
    Verify that a non-terminal update includes the discounted next-state value.

    Sets a known next-state value, then checks the TD error and resulting
    weight update for the selected action.

    Returns:
        None: This test raises an assertion error if bootstrapping is incorrect.
    """
    agent = LinearQAgent(
        learning_rate=1.0,
        discount=0.5,
        epsilon=0.0,
        seed=0,
    )
    state = agent.state(make_observation())
    next_state = agent.state(make_observation(agent_pos=(2, 1), key_pos=(4, 2)))
    agent.weights[1, next_state] = [1.0, 1.0]

    td_error = agent.update(
        state,
        action_index=0,
        reward=1.0,
        next_state=next_state,
        terminated=False,
    )

    assert td_error == 2.0
    np.testing.assert_allclose(agent.weights[0, state], [0.5, 0.5])


def test_linear_q_agent_predict_returns_environment_action() -> None:
    """
    Verify that deterministic prediction returns an available environment action.

    Gives one action a strictly higher value and disables exploration.

    Returns:
        None: This test raises an assertion error if prediction selects another
            action or returns an action index instead of an environment action.
    """
    agent = LinearQAgent(actions=[2, 5], epsilon=1.0, seed=0)
    state = agent.state(make_observation())
    agent.weights[1, state] = 1.0

    action = agent.predict(make_observation(), deterministic=True)

    assert action == 5


def test_epsilon_decay_respects_minimum() -> None:
    """
    Verify that epsilon decays but never falls below its configured minimum.

    Applies multiple decay steps to an agent with a high decay rate.

    Returns:
        None: This test raises an assertion error if epsilon crosses its minimum.
    """
    agent = LinearQAgent(
        epsilon=0.1,
        epsilon_min=0.05,
        epsilon_decay=0.5,
        seed=0,
    )

    agent.decay_epsilon()
    assert agent.epsilon == 0.05

    agent.decay_epsilon()
    assert agent.epsilon == 0.05


def test_linear_q_agent_save_and_load(tmp_path: Path) -> None:
    """
    Verify that LinearQAgent weights can be saved and restored.

    Saves non-zero weights, loads them into a fresh agent, and compares the
    restored parameters.

    Args:
        tmp_path (Path): Temporary directory supplied by pytest.

    Returns:
        None: This test raises an assertion error if the weights differ.
    """
    agent = LinearQAgent(seed=0)
    agent.weights[0, 0] = 1.25
    path = tmp_path / "linear_weights.npy"
    agent.save(path)

    restored = LinearQAgent(seed=1)
    restored.load(path)

    np.testing.assert_array_equal(restored.weights, agent.weights)
