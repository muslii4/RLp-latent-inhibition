# Import third-party packages.
import numpy as np

# Import local packages.
from src.agents.qlearning import QLearningAgent
from src.config import ExperimentConfig, GroupConfig, QLearningConfig
from src.environment import RoomEnvironment
from src.experiments import evaluate, learning_curve, make_agent, make_env, train_qlearning
from src.observations import KeyRoomObservation


class FakeEnv:
    def __init__(self, episode_length: int = 2) -> None:
        self.episode_length = episode_length
        self.resets = 0
        self.steps = 0

    def reset(self, seed: int | None = None):
        self.resets += 1
        self.steps = 0
        return np.zeros(10, dtype=np.float32), {}

    def step(self, action: int):
        self.steps += 1
        terminated = self.steps >= self.episode_length
        return np.zeros(10, dtype=np.float32), 0.0, terminated, False, {}


class GoalEnv(FakeEnv):
    def __init__(self) -> None:
        super().__init__(episode_length=1)
        self.seeds: list[int | None] = []

    def reset(self, seed: int | None = None):
        self.seeds.append(seed)
        return super().reset(seed)

    def step(self, action: int):
        return np.zeros(10, dtype=np.float32), 1.0, True, False, {}


class GoalAgent:
    def predict(self, observation, deterministic: bool = False) -> np.int64:
        return np.int64(0)


def test_train_qlearning_runs_whole_episodes_until_budget():
    agent = QLearningAgent(epsilon=1.0, epsilon_min=0.0, epsilon_decay=0.5, seed=0)
    env = FakeEnv(episode_length=2)

    steps = train_qlearning(agent, env, steps=5)

    assert steps == 6
    assert env.resets == 3
    assert np.isclose(agent.epsilon, 0.125)


def test_evaluate_returns_success_fraction_and_uses_episode_seeds():
    env = GoalEnv()

    rate = evaluate(GoalAgent(), env, episodes=3)

    assert rate == 1.0
    assert env.seeds == [0, 1, 2]


def test_passive_key():
    exposed = make_env(key_present=True)
    control = make_env(key_present=False)
    # This layout puts the key directly in front of the door.
    exposed.reset(seed=11)
    control.reset(seed=11)

    actions = exposed.unwrapped.actions
    route = [
        actions.forward, actions.forward, actions.right, actions.forward,
        actions.pickup, actions.forward, actions.left, actions.toggle,
        actions.forward, actions.forward, actions.forward, actions.right,
        actions.forward, actions.forward, actions.forward,
    ]
    for action in route:
        obs, *outcome = exposed.step(action)
        control_obs, *control_outcome = control.step(action)
        assert exposed.unwrapped.carrying is None
        assert outcome[:3] == control_outcome[:3]
        control_obs[2:4] = [3 / 8, 3 / 8]
        np.testing.assert_array_equal(obs, control_obs)
    assert outcome[1]  # The route reached the goal in both rooms.


def test_acquisition_key_is_collectible_and_unlocks_door():
    env = make_env(key_required=True)
    env.reset(seed=11)
    room = env.unwrapped
    action = room.actions

    assert room._door.is_locked
    for move in [action.forward, action.forward, action.right, action.forward]:
        env.step(move)
    env.step(action.forward)
    assert room.agent_pos == (3, 2)

    env.step(action.pickup)
    assert room.carrying is room._key
    env.step(action.forward)
    env.step(action.left)
    env.step(action.toggle)
    assert room._door.is_open


def test_make_agent_builds_qlearning_agent_from_environment():
    config = ExperimentConfig(
        seed_start=0,
        seeds=1,
        workers=1,
        exposure_steps=[0],
        training_steps=10,
        checkpoints=1,
        evaluation_episodes=1,
        groups=[GroupConfig(name="key_exposed", key_present=True)],
        qlearning=QLearningConfig(
            learning_rate=0.2,
            discount=0.9,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.9,
        ),
        algorithm="qlearning",
    )
    env = KeyRoomObservation(RoomEnvironment(key_required=True))

    agent = make_agent("qlearning", env, seed=3, config=config)

    assert isinstance(agent, QLearningAgent)
    assert agent.width == 8
    assert agent.height == 8
    assert agent.learning_rate == 0.2


def test_learning_curve_qlearning_returns_checkpoint_rates():
    config = ExperimentConfig(
        seed_start=42,
        seeds=1,
        workers=1,
        exposure_steps=[0],
        training_steps=1,
        checkpoints=2,
        evaluation_episodes=1,
        groups=[GroupConfig(name="key_exposed", key_present=True)],
        qlearning=QLearningConfig(
            learning_rate=0.01,
            discount=0.99,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.9,
        ),
        algorithm="qlearning",
    )

    rates = learning_curve(None, 0, seed=42, config=config)

    assert len(rates) == 3
    assert all(0.0 <= rate <= 1.0 for rate in rates)
