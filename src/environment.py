from collections import deque

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Wall
from minigrid.minigrid_env import MiniGridEnv


class RoomEnvironment(MiniGridEnv):
    def __init__(
        self,
        size=8,
        agent_start_pos=(1, 1),
        agent_start_dir=0,
        max_steps=128,
        **kwargs,
    ) -> None:
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir

        super().__init__(
            mission_space=MissionSpace(mission_func=self._gen_mission),
            grid_size=size,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return ""

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.goal_pos = (width - 2, height - 2)
        self.put_obj(Goal(), *self.goal_pos)

        # Vertical wall with an open door.
        for y in range(height):
            self.grid.set(width - 4, y, Wall())

        self.grid.set(
            width - 4,
            3,
            Door(COLOR_NAMES[0], is_open=True),
        )

    def _distance_to_goal(self, start, direction):
        queue = deque([(tuple(start), direction, 0)])
        visited = {(tuple(start), direction)}

        while queue:
            (x, y), current_dir, distance = queue.popleft()

            if (x, y) == self.goal_pos:
                return distance

            # Turning left and right.
            next_states = [
                ((x, y), (current_dir - 1) % 4),
                ((x, y), (current_dir + 1) % 4),
            ]

            # Moving forward.
            directions = [
                (1, 0),
                (0, 1),
                (-1, 0),
                (0, -1),
            ]

            dx, dy = directions[current_dir]
            nx, ny = x + dx, y + dy

            if 0 <= nx < self.width and 0 <= ny < self.height:
                obj = self.grid.get(nx, ny)

                if (
                    obj is None
                    or isinstance(obj, Goal)
                    or (isinstance(obj, Door) and obj.is_open)
                ):
                    next_states.append(((nx, ny), current_dir))

            for position, next_dir in next_states:
                state = (position, next_dir)

                if state not in visited:
                    visited.add(state)
                    queue.append((position, next_dir, distance + 1))

        return float("inf")

    def step(self, action):
        distance_before = self._distance_to_goal(
            self.agent_pos,
            self.agent_dir,
        )

        obs, reward, terminated, truncated, info = super().step(action)
        reward = float(reward)

        distance_after = self._distance_to_goal(
            self.agent_pos,
            self.agent_dir,
        )

        if distance_before != float("inf") and distance_after != float("inf"):
            reward += 0.1 * (distance_before - distance_after)

        reward -= 0.01

        return obs, float(reward), terminated, truncated, info
