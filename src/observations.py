# Import standard library packages.
from typing import cast

# Import third-party packages.
import gymnasium as gym
import numpy as np

# Import local packages.
from src.environment import RoomEnvironment


class KeyRoomObservation(gym.ObservationWrapper):
    def __init__(self, room: RoomEnvironment):
        """
        Constructor for the observation wrapper.

        Args:
            room (RoomEnvironment):
              The environment to wrap.
        """
        super().__init__(room)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (10,), dtype=np.float32)

    def observation(self, observation: dict) -> np.ndarray:
        """
        Convert the room state into a normalized observation vector.

        Args:
            observation (dict):
              The original environment observation.

        Returns:
            np.ndarray:
              A 10-dimensional float32 vector containing:
                - Normalized agent position (x, y).
                - Normalized key position (x, y).
                - Agent direction (one-hot encoded).
                - Carrying status.
                - Door state.
        """
        room = cast(RoomEnvironment, self.unwrapped)
        x, y = room.agent_pos
        key_x, key_y = 0, 0

        if (
            room._key is not None
            and room._key.cur_pos is not None
            and room.carrying is None
        ):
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
