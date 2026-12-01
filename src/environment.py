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
        max_steps: int = 1024,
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
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return ""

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
            1,
            Door(COLOR_NAMES[0], is_open=True),
        )

        # if self.key_present:
        #     self.place_obj(
        #         Key(COLOR_NAMES[0]),
        #         top=(1, 1),
        #         size=(width - 5, height - 2),
        #     )
        #     self.grid.set(key_x, key_y, Key(COLOR_NAMES[0]))

    # def step(self, action):
    #     front_pos = self.front_pos
    #     front_obj = self.grid.get(*front_pos)

    #     was_open = isinstance(front_obj, Door) and front_obj.is_open
    #     was_carrying = self.carrying

    #     obs, reward, terminated, truncated, info = super().step(action)
    #     reward = float(reward)

    #     if action == self.actions.pickup:
    #         if was_carrying is None and isinstance(self.carrying, Key):
    #             reward += 0.1

    #     if action == self.actions.toggle:
    #         door_after = self.grid.get(*front_pos)

    #         if isinstance(door_after, Door) and not was_open and door_after.is_open:
    #             reward += 0.2

    #     return obs, reward, terminated, truncated, info
