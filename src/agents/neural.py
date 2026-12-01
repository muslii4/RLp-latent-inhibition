# Import third party packages.
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO

# Import local packages.
from src.environment import RoomEnvironment


class NeuralAgent:
    def __init__(
        self,
        learning_rate: float,
        initial_value: float = 0.0,
    ) -> None:

        # Initialize the environment.
        self._environment = ImgObsWrapper(FullyObsWrapper(RoomEnvironment()))

        # Initialize the PPO model.
        self._model = PPO(
            "MlpPolicy",
            self._environment,
            learning_rate=learning_rate,
            ent_coef=0.01,
            verbose=1,
        )

    def predict(self, observation):
        action, _ = self._model.predict(observation)
        return action

    def update(self, total_timesteps: int) -> None:
        self._model.learn(total_timesteps=total_timesteps)
