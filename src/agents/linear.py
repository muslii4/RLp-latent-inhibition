# Import standard library packages.
from pathlib import Path

# Import third-party packages.
import numpy as np
from numpy.typing import ArrayLike

# Import local packages.
from src.agents.base import Agent
from src.agents.qlearning import DEFAULT_ACTIONS
from src.features import RoomFeatures, RoomOneHotFeatures


class LinearAgent(Agent[ArrayLike]):
    def __init__(
        self, n_features: int, learning_rate: float, initial_value: float = 0.0
    ) -> None:
        """
        Constructor for the LinearAgent class.

        Args:
            n_features (int):
                The number of features the Agent should have.

            learning_rate (float):
                The inital learning rate of the Agent.

            initial_value (float, optional):
                The initial value of the Agent's weights. Defaults to 0.0.
        """
        self.learning_rate = learning_rate
        self.weights = np.full(n_features, initial_value, dtype=float)

    def predict(self, cue: ArrayLike) -> float:
        return float(self.weights @ np.asarray(cue, dtype=float))

    def update(self, cue: ArrayLike, reward: float) -> float:
        features = np.asarray(cue, dtype=float)
        td_error = reward - self.predict(features)
        self.weights += self.learning_rate * td_error * features
        return td_error


class LinearQAgent:
    def __init__(
        self,
        encoder: str = "bearing",
        actions: list[int] | tuple[int, ...] | None = None,
        learning_rate: float = 0.05,
        discount: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        width: int = 8,
        height: int = 8,
        seed: int = 42,
    ) -> None:
        """
        Linear Q-learning with one weight vector per action.

        Has the same interface as QLearningAgent (state, act, predict,
        update, decay_epsilon), so the same training and evaluation code
        works for both. The state is a binary feature vector, and the
        learning rate is divided by the number of active features so the
        effective step size does not depend on the encoder.

        Args:
            actions (list[int] | tuple[int, ...] | None):
                Environment actions. Defaults to left, right, forward,
                pickup and toggle.

            learning_rate (float): Step size before normalisation.
            discount (float): Discount factor (gamma).
            epsilon (float): Initial exploration rate.
            epsilon_min (float): Lowest exploration rate.
            epsilon_decay (float): Multiplicative decay applied per episode.
            width (int): Environment width, used by the feature encoder.
            height (int): Environment height, used by the feature encoder.
            seed (int): Random seed for exploration and tie-breaking.
        """
        self.actions = list(DEFAULT_ACTIONS if actions is None else actions)
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        if encoder == "bearing":
            self.encoder = RoomFeatures(width, height)
        elif encoder == "onehot":
            self.encoder = RoomOneHotFeatures(width, height)
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

        self.sparse_encoder = isinstance(self.encoder, RoomOneHotFeatures)
        self.weights = np.zeros((len(self.actions), self.encoder.size))
        self.rng = np.random.default_rng(seed)

    def state(self, observation: np.ndarray) -> np.ndarray | int:
        return self.encoder(observation)

    def act(self, state: np.ndarray | int, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.actions)))

        if self.sparse_encoder:
            values = self.weights[:, int(state)]
        else:
            values = self.weights @ state

        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))

    def predict(self, observation: np.ndarray, deterministic: bool = False) -> np.int64:
        index = self.act(self.state(observation), explore=not deterministic)
        return np.int64(self.actions[index])

    def update(
        self,
        state: np.ndarray | int,
        action_index: int,
        reward: float,
        next_state: np.ndarray | int,
        terminated: bool,
    ) -> float:
        """Apply one semi-gradient Q-learning update."""

        if self.sparse_encoder:
            state_index = int(state)
            next_index = int(next_state)

            current = float(self.weights[action_index, state_index])

            bootstrap = 0.0 if terminated else float(self.weights[:, next_index].max())

            td_error = float(reward) + self.discount * bootstrap - current

            self.weights[action_index, state_index] += self.learning_rate * td_error

        else:
            current = float(self.weights[action_index] @ state)

            bootstrap = 0.0 if terminated else float((self.weights @ next_state).max())

            td_error = float(reward) + self.discount * bootstrap - current

            step = self.learning_rate / max(1.0, float(state.sum()))
            self.weights[action_index] += step * td_error * state

        return td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.weights)

    def load(self, path: str | Path) -> None:
        self.weights = np.load(path)
