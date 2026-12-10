# Import third-party packages.
import numpy as np


class RoomLinearFeatures:
    def __init__(self, width: int = 8, height: int = 8) -> None:
        """
        Binary features for a linear agent: exactly two are active per state.

        Block 1 (pose): agent position x direction x stage, where stage is
        (carrying, door open). This is how the agent learns where to walk.

        Block 2 (key): the key's position relative to the agent x the agent's
        direction, with one extra "no key visible" value (key absent or carried).
        These weights are shared across all agent positions, and are the only
        place the key enters the representation.

        Args:
            width (int): Environment width.
            height (int): Environment height.
        """
        self.width = width
        self.height = height
        self.n_pose = width * height * 4 * 4
        self.n_relative = (2 * width - 1) * (2 * height - 1) + 1  # last = no key
        self.size = self.n_pose + self.n_relative * 4 * 4
        self.n_active = 2

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        """
        Return the indices of the two active features.

        Args:
            observation (np.ndarray): The 10-dimensional KeyRoomObservation.

        Returns:
            np.ndarray: Array of two feature indices.
        """
        x = round(float(observation[0]) * self.width)
        y = round(float(observation[1]) * self.height)
        key_x = round(float(observation[2]) * self.width)
        key_y = round(float(observation[3]) * self.height)
        direction = int(np.argmax(observation[4:8]))
        stage = int(observation[8] > 0.5) * 2 + int(observation[9] > 0.5)

        pose = ((y * self.width + x) * 4 + direction) * 4 + stage

        if (key_x, key_y) == (0, 0):  # (0, 0) is a wall: key absent or carried
            relative = self.n_relative - 1
        else:
            dx = key_x - x + self.width - 1
            dy = key_y - y + self.height - 1
            relative = dy * (2 * self.width - 1) + dx
        key = self.n_pose + (relative * 4 + direction) * 4 + stage
        return np.array([pose, key])
