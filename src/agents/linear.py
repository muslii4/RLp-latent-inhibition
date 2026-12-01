# Import third party packages.
import numpy as np
from numpy.typing import ArrayLike

# Import local packages.
from src.agents.base import Agent


class LinearAgent(Agent[ArrayLike]):
    def __init__(
        self, n_features: int, learning_rate: float, initial_value: float = 0.0
    ) -> None:
        self.learning_rate = learning_rate
        self.weights = np.full(n_features, initial_value, dtype=float)

    def predict(self, cue: ArrayLike) -> float:
        return float(self.weights @ np.asarray(cue, dtype=float))

    def update(self, cue: ArrayLike, reward: float) -> float:
        features = np.asarray(cue, dtype=float)
        td_error = reward - self.predict(features)
        self.weights += self.learning_rate * td_error * features
        return td_error
