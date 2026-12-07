# Import standard library packages.
import pickle
from collections import defaultdict
from pathlib import Path

# Import third-party packages.
import numpy as np

# The MiniGrid actions used by the agent: left, right, forward, pickup, toggle.
DEFAULT_ACTIONS = (0, 1, 2, 3, 5)


class QLearningAgent:
    def __init__(
        self,
        actions: list[int] | tuple[int, ...] | None = None,
        learning_rate: float = 0.1,
        discount: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        width: int = 8,
        height: int = 8,
        seed: int = 42,
    ) -> None:
        """
        Constructor for the tabular Q-learning agent.

        Args:
            actions (list[int] | tuple[int, ...] | None):
                Environment actions the agent may choose from.
                Defaults to left, right, forward, pickup and toggle.

            learning_rate (float):
                Step size (alpha) used in every update.

            discount (float):
                Discount factor (gamma) for future rewards.

            epsilon (float):
                Initial exploration rate.

            epsilon_min (float):
                Lowest exploration rate reached by decay.

            epsilon_decay (float):
                Multiplicative epsilon decay applied per episode.

            width (int):
                Environment width, used to discretize observations.

            height (int):
                Environment height, used to discretize observations.

            seed (int):
                Random seed for exploration and tie-breaking.
        """
        self.actions = list(DEFAULT_ACTIONS if actions is None else actions)
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)
        self.q: defaultdict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(len(self.actions))
        )

    def state(self, observation: np.ndarray) -> tuple:
        """
        Convert a KeyRoomObservation vector into a discrete state.

        The agent sees agent position, direction, carrying status, key
        position and door open status. The door's locked status is not part
        of the observation, so it is shared between the unlocked exposure room
        and the locked training room.

        Args:
            observation (np.ndarray):
                The 10-dimensional KeyRoomObservation vector.

        Returns:
            tuple: Discretized state used as the Q-table key.
        """
        return (
            round(float(observation[0]) * self.width),
            round(float(observation[1]) * self.height),
            int(np.argmax(observation[4:8])),
            int(round(float(observation[8]))),
            round(float(observation[2]) * self.width),
            round(float(observation[3]) * self.height),
            int(round(float(observation[9]))),
        )

    def act(self, state: tuple, explore: bool = True) -> int:
        """
        Choose an action index for a state.

        Args:
            state (tuple): Discretized state.

            explore (bool):
                If True, use epsilon-greedy exploration.
                If False, act greedily. Ties are broken randomly.

        Returns:
            int: Index into self.actions.
        """
        values = self.q[state]
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.actions)))

        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))

    def predict(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> np.int64:
        """
        Select an environment action for an observation.

        Args:
            observation (np.ndarray):
                The 10-dimensional KeyRoomObservation vector.

            deterministic (bool):
                If True, disable exploration.

        Returns:
            np.int64: The selected environment action.
        """
        index = self.act(self.state(observation), explore=not deterministic)
        return np.int64(self.actions[index])

    def update(
        self,
        state: tuple,
        action_index: int,
        reward: float,
        next_state: tuple,
        terminated: bool,
    ) -> float:
        """
        Apply one Q-learning update.

        Args:
            state (tuple): State before the action.

            action_index (int): Index of the chosen action.

            reward (float): Reward received from the environment.

            next_state (tuple): State after the action.

            terminated (bool):
                Whether the episode terminated. Truncated episodes still
                bootstrap from the next state.

        Returns:
            float: The temporal difference (TD) error before the update.
        """
        values = self.q[state]
        next_values = self.q.get(next_state)
        bootstrap = 0.0 if next_values is None else float(next_values.max())
        target = float(reward) + (0.0 if terminated else self.discount * bootstrap)
        td_error = target - float(values[action_index])
        values[action_index] += self.learning_rate * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Decay the exploration rate, never going below epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        """
        Save the Q-table to disk.

        Args:
            path (str | Path): Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(dict(self.q), file)

    def load(self, path: str | Path) -> None:
        """
        Load a Q-table from disk.

        Args:
            path (str | Path): Source file path.
        """
        with Path(path).open("rb") as file:
            table = pickle.load(file)
        self.q = defaultdict(lambda: np.zeros(len(self.actions)))
        self.q.update(table)
