# Import standard library packages.
from pathlib import Path

# Import third-party packages.
import numpy as np
from numpy.typing import ArrayLike

# Import local packages.
from src.agents.base import Agent
from src.agents.qlearning import DEFAULT_ACTIONS
from src.features import RoomLinearFeatures


class LinearAgent(Agent[ArrayLike]):
    def __init__(
        self, n_features: int, learning_rate: float, initial_value: float = 0.0
    ) -> None:
        """
        Initialize the LinearAgent with its learning parameters and weights.

        Args:
            n_features (int): The number of features the agent should have.
            learning_rate (float): The initial learning rate of the agent.
            initial_value (float): The initial value of the agent's weights.
                Defaults to 0.0.
        """
        self.learning_rate = learning_rate
        self.weights = np.full(n_features, initial_value, dtype=float)

    def predict(self, cue: ArrayLike) -> float:
        """
        Calculate the predicted value for the given feature vector.

        Args:
            cue (ArrayLike): The feature vector representing the current input.

        Returns:
            float: The predicted value.
        """
        return float(self.weights @ np.asarray(cue, dtype=float))

    def update(self, cue: ArrayLike, reward: float) -> float:
        """
        Update the weights using the prediction error and received reward.

        Args:
            cue (ArrayLike): The feature vector representing the current input.
            reward (float): The reward received.

        Returns:
            td_error (float): The temporal difference error.
        """
        features = np.asarray(cue, dtype=float)
        td_error = reward - self.predict(features)
        self.weights += self.learning_rate * td_error * features
        return td_error


class LinearQAgent:
    def __init__(
        self,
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
        Initialize the LinearQAgent with its learning parameters and encoder.

        Args:
            actions (list[int] | tuple[int, ...] | None): The available
                environment actions. Defaults to left, right, forward, pickup
                and toggle.
            learning_rate (float): The learning rate before dividing by the
                number of active features.
            discount (float): The discount factor.
            epsilon (float): The initial exploration rate.
            epsilon_min (float): The minimum exploration rate.
            epsilon_decay (float): The multiplicative exploration rate decay
                applied after each episode.
            width (int): The environment width.
            height (int): The environment height.
            seed (int): The random seed used for exploration and tie-breaking.
        """
        self.actions = list(DEFAULT_ACTIONS if actions is None else actions)
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.encoder = RoomLinearFeatures(width, height)
        self.weights = np.zeros((len(self.actions), self.encoder.size))
        self.rng = np.random.default_rng(seed)

    def state(self, observation: np.ndarray) -> np.ndarray:
        """
        Encode an environment observation into a feature vector.

        Args:
            observation (np.ndarray): The environment observation.

        Returns:
            np.ndarray: The encoded feature vector.
        """
        return self.encoder(observation)

    def values(self, state: np.ndarray) -> np.ndarray:
        """
        Calculate the Q-values for all actions using the active weights.

        Args:
            state (np.ndarray): The binary feature vector representing the
                current state.

        Returns:
            np.ndarray: The Q-values for all available actions.
        """
        return self.weights[:, state].sum(axis=1)

    def act(self, state: np.ndarray, explore: bool = True) -> int:
        """
        Select an action using an epsilon-greedy policy.

        Args:
            state (np.ndarray): The binary feature vector representing the
                current state.
            explore (bool): Whether exploration is enabled. Defaults to True.

        Returns:
            int: The index of the selected action.
        """
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.actions)))
        values = self.values(state)
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))

    def predict(self, observation: np.ndarray, deterministic: bool = False) -> np.int64:
        """
        Predict the next action based on the current environment observation.

        Args:
            observation (np.ndarray): The environment observation.
            deterministic (bool): Whether to disable exploration. Defaults to
                False.

        Returns:
            np.int64: The selected environment action.
        """
        index = self.act(self.state(observation), explore=not deterministic)
        return np.int64(self.actions[index])

    def update(
        self,
        state: np.ndarray,
        action_index: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> float:
        """
        Apply one semi-gradient Q-learning update to the action weights.

        Args:
            state (np.ndarray): The current state's binary feature vector.
            action_index (int): The index of the action taken.
            reward (float): The reward received after taking the action.
            next_state (np.ndarray): The next state's binary feature vector.
            terminated (bool): Whether the episode has terminated.

        Returns:
            td_error (float): The temporal difference error.
        """
        current = float(self.values(state)[action_index])
        bootstrap = 0.0 if terminated else float(self.values(next_state).max())
        td_error = float(reward) + self.discount * bootstrap - current
        step = self.learning_rate / len(state)
        self.weights[action_index, state] += step * float(np.clip(td_error, -1.0, 1.0))
        return td_error

    def decay_epsilon(self) -> None:
        """
        Decrease the exploration rate without going below its minimum.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        """
        Save the agent's weights to a NumPy file.

        Args:
            path (str | Path): The destination path for the weights file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.weights)

    def load(self, path: str | Path) -> None:
        """
        Load the agent's weights from a NumPy file.

        Args:
            path (str | Path): The path to the saved weights file.
        """
        self.weights = np.load(path)
