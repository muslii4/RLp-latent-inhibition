# Import third party packages.
import pygame
from minigrid.manual_control import ManualControl

# Import local packages.
from src.environment import RoomEnvironment
from src.agents.neural import NeuralAgent

# Initialize pygame to avoid error on program exit.
pygame.init()


def main():
    # environment = RoomEnvironment(
    #     render_mode="human", key_present=True, key_required=False
    # )

    # Enable manual control for testing.
    # manual_control = ManualControl(environment, seed=42)
    # manual_control.start()
    agent = NeuralAgent(learning_rate=0.0003)
    agent.update(total_timesteps=100000)
    agent._model.save("ppo_room")


if __name__ == "__main__":
    main()
