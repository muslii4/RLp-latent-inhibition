from collections import deque

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Key, Wall
from minigrid.minigrid_env import MiniGridEnv


class RoomEnvironment(MiniGridEnv):
    def __init__(
        self,
        size=8,
        agent_start_pos=(1, 1),
        agent_start_dir=0,
        max_steps=128,
        key_present: bool | None = None,
        key_required: bool = False,
        **kwargs,
    ) -> None:
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.key_required = key_required
        self.key_present = key_required if key_present is None else key_present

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

        self.goal_pos = (width - 2, height - 2)
        self.put_obj(Goal(), *self.goal_pos)

        wall_x = width - 4
        for y in range(height):
            self.grid.set(wall_x, y, Wall())

        door_color = COLOR_NAMES[0]
        self._door = Door(
            door_color, is_open=not self.key_required, is_locked=self.key_required
        )
        self.put_obj(self._door, wall_x, 3)

        left_top = (1, 1)
        left_size = (wall_x - 1, height - 2)
        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        elif self.key_required:
            self.place_agent(top=left_top, size=left_size)
        else:
            self.place_agent()

        self._key = None
        if self.key_present:
            self._key = Key(door_color)
            self.place_obj(self._key, top=left_top, size=left_size)

    def _distance(self, target, *, interact=False):
        target = tuple(target)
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
                ((x, y), (current_dir - 1) % 4),
                ((x, y), (current_dir + 1) % 4),
            ]

            # Moving forward.
            nx, ny = next_pos

            if 0 <= nx < self.width and 0 <= ny < self.height:
                obj = self.grid.get(nx, ny)

                if (
                    obj is None
                    or isinstance(obj, Goal)
                    or (
                        isinstance(obj, Door)
                        and (obj.is_open or (self.key_required and not obj.is_locked))
                    )
                ):
                    next_states.append(((nx, ny), current_dir))

            for position, next_dir in next_states:
                state = (position, next_dir)

                if state not in visited:
                    visited.add(state)
                    queue.append((position, next_dir, distance + 1))

        return float("inf")

    def _remaining_distance(self):
        if self._door.is_locked and self._key is not None:
            stage_cost = self.width + self.height
            if self.carrying is self._key:
                return stage_cost + self._distance(self._door.cur_pos, interact=True)
            return 2 * stage_cost + self._distance(self._key.cur_pos, interact=True)
        return self._distance(self.goal_pos)

    def step(self, action):
        distance_before = self._remaining_distance()
        obs, reward, terminated, truncated, info = super().step(action)
        reward = float(reward)

        distance_after = self._remaining_distance()

        if distance_before != float("inf") and distance_after != float("inf"):
            reward += 0.1 * (distance_before - distance_after)

        reward -= 0.01

        return obs, float(reward), terminated, truncated, info
