# Import standard library packages.
from collections import deque

# Import third-party packages.
from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Key, Point, Wall
from minigrid.minigrid_env import MiniGridEnv


class _PassiveKey(Key):
    def can_overlap(self) -> bool:
        return True

    def can_pickup(self) -> bool:
        return False


class RoomEnvironment(MiniGridEnv):
    def __init__(
        self,
        size=8,
        agent_start_pos=(1, 1),
        agent_start_dir=0,
        max_steps=128,
        key_present: bool | None = None,
        key_required: bool = False,
        door_open: bool | None = None,
        passive_key: bool = False,
        **kwargs,
    ) -> None:
        """
        Constructor for the custom room environment.

        Args:
            size (int):
                Width and height of the square grid.

            agent_start_pos (tuple[int, int] | None):
                Initial agent position.
                If None, the agent is placed randomly.

            agent_start_dir (int):
                Initial agent direction (0-3).

            max_steps (int):
                Maximum number of steps per episode.

            key_present (bool | None):
                Whether a key is placed in the environment.
                If None, defaults to the value of key_required.

            key_required (bool):
                Whether the key is required to unlock the door.

            door_open (bool | None):
                Whether the door starts open. If None, defaults to
                the opposite of key_required (an unlocked door starts open).

            passive_key (bool):
                Whether a key in an unlocked room is passable and cannot be picked up.

            **kwargs:
                Additional arguments passed to MiniGridEnv.
        """
        # Initialize the environment attributes.
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.key_required = key_required
        self.key_present = key_required if key_present is None else key_present
        self.door_open = (not key_required) if door_open is None else door_open
        self.passive_key = passive_key and not key_required

        # Initialize the MiniGrid Environment.
        super().__init__(
            mission_space=MissionSpace(mission_func=self._gen_mission),
            grid_size=size,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission() -> str:
        return ""

    def _gen_grid(self, width: int, height: int) -> None:
        """
        Generate the room grid with walls, a goal, a door, and an optional key.

        Args:
            width (int):
                Width of the grid environment.

            height (int):
                Height of the grid environment.
        """
        # Create a Grid bounded with walls spanning an entire column.
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        # Create a Goal for the Agent (i.e. the exit of the grid)
        self.goal_pos = (width - 2, height - 2)
        self.put_obj(Goal(), *self.goal_pos)

        # Create the Wall at the middle.
        wall_x = width - 4
        for y in range(height):
            self.grid.set(wall_x, y, Wall())

        # Create the Door at the Wall to move from one room to the other.
        # The Door can be locked and closed or unlocked and open, depending on the value of self.key_required.
        door_color = COLOR_NAMES[0]
        self._door = Door(
            door_color, is_open=self.door_open, is_locked=self.key_required
        )
        self.put_obj(self._door, wall_x, 3)

        # Place the agent at the environment.
        left_top = (1, 1)
        left_size = (wall_x - 1, height - 2)
        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        elif self.key_required:
            self.place_agent(top=left_top, size=left_size)
        else:
            self.place_agent()

        # Place a Key if specified by the arguments.
        self._key = None
        if self.key_present:
            key_type = _PassiveKey if self.passive_key else Key
            self._key = key_type(door_color)
            self.place_obj(self._key, top=left_top, size=left_size)

    def _distance(self, target: Point, *, interact: bool = False) -> float:
        """
        Calculate the shortest action distance to a target using BFS.

        The search considers the agent's position and direction. Turning and
        moving each count as one action.

        Args:
            target (Point):
                Target grid position.

            interact (bool):
                If True, calculate the distance to the position
                directly in front of the agent, suitable for interaction.
                Defaults to False.

        Returns:
            float:
                Minimum number of actions required to reach the target,
                or infinity if the target is unreachable.
        """
        target = (int(target[0]), int(target[1]))
        start, direction = self.agent_pos, self.agent_dir
        queue = deque([(tuple(start), direction, 0)])
        visited = {(tuple(start), direction)}
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))

        while queue:
            (x, y), current_dir, distance = queue.popleft()

            dx, dy = directions[current_dir]
            next_pos = (x + dx, y + dy)
            if (next_pos if interact else (x, y)) == target:
                return distance

            # Turning left and right.
            next_states = [
                ((x, y), (current_dir - 1) % 4, 1),
                ((x, y), (current_dir + 1) % 4, 1),
            ]

            # Moving forward.
            nx, ny = next_pos

            if 0 <= nx < self.width and 0 <= ny < self.height:
                obj = self.grid.get(nx, ny)

                if obj is None or obj.can_overlap():
                    next_states.append(((nx, ny), current_dir, 1))
                elif isinstance(obj, Door) and not obj.is_locked:
                    # Crossing a closed door costs one extra action to toggle it.
                    next_states.append(((nx, ny), current_dir, 2))

            for position, next_dir, cost in next_states:
                state = (position, next_dir)

                if state not in visited:
                    visited.add(state)
                    queue.append((position, next_dir, distance + cost))

        return float("inf")

    def _remaining_distance(self) -> float:
        """
        Estimate the remaining action distance to complete the objective.

        If the door is locked and a key exists, the estimate includes the
        actions needed to collect the key, unlock the door, and reach the goal.

        Returns:
            float:
                Estimated remaining action distance, or infinity if the
                required target is unreachable.
        """
        if (
            self._door.is_locked
            and self._key is not None
            and self._key.cur_pos is not None
        ):
            stage_cost = self.width + self.height
            if self.carrying is self._key and self._door.cur_pos is not None:
                return stage_cost + self._distance(self._door.cur_pos, interact=True)
            return 2 * stage_cost + self._distance(self._key.cur_pos, interact=True)
        return self._distance(self.goal_pos)

    def step(self, action):
        """
        Execute an action and calculate the shaped reward.

        The reward is adjusted according to the change in estimated remaining
        distance to the objective. A small step penalty encourages efficiency.

        Args:
            action (int):
                Action selected by the agent.

        Returns:
            tuple:
                observation:
                    Updated environment observation.

                float:
                    Modified reward after distance-based shaping and penalty.

                bool:
                    Whether the episode has terminated.

                bool:
                    Whether the episode has been truncated.

                dict:
                    Additional environment information.
        """
        distance_before = self._remaining_distance()
        obs, reward, terminated, truncated, info = super().step(action)
        reward = float(reward)
        distance_after = self._remaining_distance()
        if distance_before != float("inf") and distance_after != float("inf"):
            reward += 0.1 * (distance_before - distance_after)

        reward -= 0.01
        return obs, float(reward), terminated, truncated, info
