import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.environment import RoomEnvironment


class KeyRoomObservation(gym.ObservationWrapper):
    def __init__(self, room: RoomEnvironment):
        super().__init__(room)
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, (10,), dtype=np.float32
        )

    def observation(self, observation):
        room = self.unwrapped
        x, y = room.agent_pos
        key_x, key_y = 0, 0

        if room._key is not None and room.carrying is None:
            key_x, key_y = room._key.cur_pos

        return np.array(
            [
                x / room.width,
                y / room.height,
                key_x / room.width,
                key_y / room.height,
                room.agent_dir == 0,
                room.agent_dir == 1,
                room.agent_dir == 2,
                room.agent_dir == 3,
                room.carrying is not None,
                room._door.is_open,
            ],
            dtype=np.float32,
        )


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
        initial_value: float = 0.0,
        key_required: bool = False,
        key_present: bool | None = None,
        seed: int = 42,
    ) -> None:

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