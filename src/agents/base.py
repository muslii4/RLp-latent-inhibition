# Import standard library packages.
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

Cue = TypeVar("Cue", default=int)


class Agent(ABC, Generic[Cue]):
    @abstractmethod
    def predict(self, cue: Cue) -> float:
        """
        Predict the expected reward for a given cue index.

        Args:
            cue (Cue): The input cue.

        Returns:
            float: The predicted reward.
        """
        pass

    @abstractmethod
    def update(self, cue: Cue, reward: float) -> float:
        """
        Learn from one trial and return the temporal
        difference (TD) error computed before the update.

        Args:
            cue (Cue): The input cue.
            reward (float): The observed reward.

        Returns:
            float: The TD error.
        """
        pass
