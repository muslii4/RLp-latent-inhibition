# Import third party packages.
import gymnasium as gym
import numpy as np
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO

# Import local packages.
from src.environment import RoomEnvironment


class KeyRoomObservation(gym.ObservationWrapper):
    def __init__(self, room: RoomEnvironment):
        super().__init__(room)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (10,), dtype=np.float32)

    def observation(self, observation):
        room = self.unwrapped
        x, y = room.agent_pos
        key_x, key_y = room._key.cur_pos if room.carrying is None else (0, 0)
        return np.array(
            [
                x / room.width,
                y / room.height,
                key_x / room.width,
                key_y / room.height,
                *(room.agent_dir == direction for direction in range(4)),
                room.carrying is not None,
                room._door.is_open,
            ],
            dtype=np.float32,
        )


def make_neural_env(key_required: bool = False, render_mode: str | None = None):
    room = RoomEnvironment(key_required=key_required, render_mode=render_mode)
    if key_required:
        return KeyRoomObservation(room)
    return ImgObsWrapper(FullyObsWrapper(room))


class NeuralAgent:
    def __init__(
        self,
        learning_rate: float,
        initial_value: float = 0.0,
        key_required: bool = False,
    ) -> None:

        # Initialize the environment.
        self._environment = make_neural_env(key_required=key_required)

        # Initialize the PPO model.
        self._model = PPO(
            "MlpPolicy",
            self._environment,
            learning_rate=learning_rate,
            ent_coef=0.01,
            verbose=1,
            n_steps=512 if key_required else 2048,
            seed=42 if key_required else None,
            device="cpu" if key_required else "auto",
        )

    def predict(self, observation):
        action, _ = self._model.predict(observation)
        return action

    def update(self, total_timesteps: int) -> None:
        self._model.learn(total_timesteps=total_timesteps)
