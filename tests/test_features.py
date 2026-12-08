# Import third-party packages.
import numpy as np

# Import local packages.
from src.agents.linear import LinearQAgent
from src.features import RoomFeatures


def test_bearing_buckets() -> None:
    """
    Verify that relative target positions are mapped to the correct bearing buckets.

    Tests both a target located far ahead and to the right, and an adjacent
    target directly ahead of the agent.

    Returns:
        None: This test raises an assertion error if either bearing is incorrect.
    """
    assert RoomFeatures.bearing((1, 1), 0, (4, 3)) == 11  # far ahead, to the right
    assert RoomFeatures.bearing((3, 3), 0, (4, 3)) == 7  # adjacent ahead, aligned


def test_features_are_binary_with_four_active() -> None:
    """
    Verify that room features are binary and exactly four features are active.

    Encodes a sample observation using an 8x8 room and checks that the resulting
    feature vector has the expected dimensions, contains only binary values,
    and activates exactly four features: the key, door, goal bearings, and bias.

    Returns:
        None: This test raises an assertion error if any feature condition fails.
    """
    encoder = RoomFeatures(8, 8)
    obs = np.array([1 / 8, 1 / 8, 3 / 8, 2 / 8, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    features = encoder(obs)
    assert features.shape == (encoder.size,)
    assert set(np.unique(features)) <= {0.0, 1.0}
    assert features.sum() == 4  # key, door, goal bearings and the bias


def test_linear_q_update_matches_td_rule() -> None:
    """
    Verify that the linear Q-agent update follows the temporal-difference rule.

    Initializes an agent with a learning rate of 1.0, activates a single
    state feature, and performs a terminal update with a reward of +1.0.
    Checks that the resulting TD error and corresponding weight update
    match the expected values.

    Returns:
        None: This test raises an assertion error if the TD error or weight
            update differs from the expected result.
    """
    agent = LinearQAgent(learning_rate=1.0, seed=0)
    state = np.zeros(agent.encoder.size)
    state[0] = 1.0
    td_error = agent.update(state, 0, 1.0, state, terminated=True)
    assert td_error == 1.0
    assert agent.weights[0, 0] == 1.0
