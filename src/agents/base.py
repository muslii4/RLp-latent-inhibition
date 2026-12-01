# Import standard library packages.
from abc import ABC, abstractmethod
from typing import Generic, TypeVar


Cue = TypeVar("Cue", default=int)


class Agent(ABC, Generic[Cue]):
    @abstractmethod
    def predict(self, cue: Cue) -> float:
        pass

    @abstractmethod
    def update(self, cue: Cue, reward: float) -> float:
        pass
