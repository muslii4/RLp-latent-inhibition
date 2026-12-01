# Import standard library packages.
from abc import abstractmethod
from random import randint

# Import third party packages.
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
        max_steps: int | None = None,
        key_present: bool = True,
        key_required: bool = False,
        **kwargs,
    ) -> None:
        # Set the agent's starting position and direction.
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir

        self.key_present = key_present
        self.key_required = key_required

        # Create a MissionSpace instance.
        mission_space = MissionSpace(mission_func=self._gen_mission)

        # Initialize the MiniGridEnv.
        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            max_steps=256,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return ""

    @abstractmethod
    def _gen_grid(self, width, height):
        # Create the enviroment's grid.
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        # Place the agent inside the grid.
        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        # Create the exit (goal) of the grid.
        self.put_obj(Goal(), width - 2, height - 2)

        # Add door, wall and key.
        for h in range(height):
            self.grid.set(width - 4, h, Wall())

        self.grid.set(
            width - 4,
            randint(1, height - 2),
            Door(COLOR_NAMES[0], is_locked=self.key_required),
        )

        if self.key_present:
            key_x = None
            key_y = None
            while (
                key_x is None
                or key_y is None
                or (key_x == self.agent_pos[0] and key_y == self.agent_pos[1])
            ):
                key_x = randint(1, width - 5)
                key_y = randint(1, height - 2)

            self.grid.set(key_x, key_y, Key(COLOR_NAMES[0]))
