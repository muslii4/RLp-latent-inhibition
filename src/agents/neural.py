# Import third-party packages.
from stable_baselines3 import PPO

# Import local packages.
from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def make_neural_env(
    key_required=False,
    key_present=None,
    render_mode=None,
):
    room = RoomEnvironment(
        key_required=key_required,
        key_present=key_present,
        render_mode=render_mode,
    )
    return KeyRoomObservation(room)


class NeuralAgent:
    def __init__(
        self,
        learning_rate: float,
        key_required: bool = False,
        key_present: bool | None = None,
        seed: int = 42,
    ) -> None:
        """
        Constructor for the PPO-based neural agent.

        Args:
            learning_rate (float):
                Learning rate used by the PPO optimizer.

            key_required (bool): Whether the agent must collect a key to reach the goal.

            key_present (bool | None):
                Whether a key is placed in the environment.
                If None, the environment uses its default configuration.

            seed (int):
                Random seed for reproducibility.
        """
        self._environment = make_neural_env(
            key_required=key_required,
            key_present=key_present,
        )
        self._model = PPO(
            "MlpPolicy",
            self._environment,
            learning_rate=learning_rate,
            ent_coef=0.01,
            verbose=1,
            n_steps=1000,
            batch_size=100,
            seed=seed,
            device="cpu",
        )

    def predict(self, observation):
        action, _ = self._model.predict(observation)
        return action

    def update(self, total_timesteps: int) -> None:
        self._model.learn(total_timesteps=total_timesteps)
