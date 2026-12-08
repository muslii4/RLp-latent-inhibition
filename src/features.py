# Import third-party packages.
import numpy as np

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


class RoomFeatures:
    def __init__(self, width: int = 8, height: int = 8) -> None:
        """
        Encode a KeyRoomObservation as binary features for a linear agent.

        Features are egocentric: for the key, the door and the goal, the
        agent sees where the target is relative to its own position and
        facing direction (ahead/behind/aligned x left/right/aligned).
        Every bearing block is multiplied by a task stage (no key, carrying
        the key, door open), so the same bearing can mean different things
        in different stages. A bias feature is included in each stage.

        Args:
            width (int): Environment width.

            height (int): Environment height.
        """
        self.width = width
        self.height = height
        self.door = (width - 4, 3)
        self.goal = (width - 2, height - 2)
        self.key_block = 13  # 12 bearings + "no key visible"
        self.block = self.key_block + 12 + 12 + 1
        self.size = 3 * self.block

    @staticmethod
    def bearing(
        position: tuple[int, int], direction: int, target: tuple[int, int]
    ) -> int:
        """
        Bucketed position of a target relative to the agent.

        Returns:
            int: Index in [0, 12): forward bucket (behind, level, adjacent,
            far) times lateral bucket (left, aligned, right).
        """
        dx, dy = target[0] - position[0], target[1] - position[1]
        forward = DIRECTIONS[direction]
        right = DIRECTIONS[(direction + 1) % 4]
        ahead = dx * forward[0] + dy * forward[1]
        side = dx * right[0] + dy * right[1]
        ahead_bucket = 0 if ahead < 0 else 1 if ahead == 0 else 2 if ahead == 1 else 3
        side_bucket = 0 if side < 0 else 1 if side == 0 else 2
        return ahead_bucket * 3 + side_bucket

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        x = round(float(observation[0]) * self.width)
        y = round(float(observation[1]) * self.height)
        key = (
            round(float(observation[2]) * self.width),
            round(float(observation[3]) * self.height),
        )
        direction = int(np.argmax(observation[4:8]))
        carrying = observation[8] > 0.5
        door_open = observation[9] > 0.5
        stage = 2 if door_open else 1 if carrying else 0

        # The key is reported at (0, 0) when absent or carried; (0, 0) is a wall.
        key_index = 12 if key == (0, 0) else self.bearing((x, y), direction, key)

        features = np.zeros(self.size)
        base = stage * self.block
        features[base + key_index] = 1.0
        features[base + self.key_block + self.bearing((x, y), direction, self.door)] = (
            1.0
        )
        features[
            base + self.key_block + 12 + self.bearing((x, y), direction, self.goal)
        ] = 1.0
        features[base + self.block - 1] = 1.0
        return features


class RoomOneHotFeatures:
    """
    Encode each observable room state as a unique integer index.

    This is an exact-state, one-hot representation. It preserves the
    information in KeyRoomObservation instead of grouping positions
    into coarse egocentric bearings.

    The encoder does not receive or encode key_required.
    """

    def __init__(self, width: int = 8, height: int = 8) -> None:
        """
        Initialize the room state encoder.

        Args:
            width (int): The width of the room in positions.
            height (int): The height of the room in positions.
        """
        self.width = width
        self.height = height
        self.n_positions = width * height

        # Agent position × direction × key position × carrying × door state.
        self.size = self.n_positions * 4 * self.n_positions * 2 * 2

    def __call__(self, observation: np.ndarray) -> int:
        """
        Encode an observation into a unique integer state index.

        Args:
            observation (np.ndarray): The observable room state containing
                agent position, direction, key position, carrying status,
                and door state.

        Returns:
            index (int): The unique integer index representing the
                observable room state.
        """
        x = round(float(observation[0]) * self.width)
        y = round(float(observation[1]) * self.height)

        key_x = round(float(observation[2]) * self.width)
        key_y = round(float(observation[3]) * self.height)

        direction = int(np.argmax(observation[4:8]))
        carrying = int(observation[8] > 0.5)
        door_open = int(observation[9] > 0.5)

        agent_position = y * self.width + x
        key_position = key_y * self.width + key_x

        # Mixed-radix encoding of the complete observable state.
        index = agent_position
        index = index * 4 + direction
        index = index * self.n_positions + key_position
        index = index * 2 + carrying
        index = index * 2 + door_open

        return index
