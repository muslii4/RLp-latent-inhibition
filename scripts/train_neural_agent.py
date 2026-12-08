# Import standard library packages.
from argparse import ArgumentParser

# Import third-party packages.
import pygame

# Import local packages.
from src.agents.neural import NeuralAgent

# Initialize pygame to avoid error on program exit.
pygame.init()


def main(key_required: bool = False, key_present: bool | None = True):
    """
    Main function to train and save an Agent.

    Args:
        key_required (bool, optional):
            Command Line argument, designated to describe if the Agent needs
            a key (i.e. the Door is locked or not). Defaults to False.
    """
    # Create and train the agent.
    agent = NeuralAgent(
        learning_rate=0.001, key_required=key_required, key_present=key_present
    )
    agent.update(total_timesteps=65536 if key_required else 500000)
    agent._model.save("ppo_room_key" if key_required else "ppo_room")


if __name__ == "__main__":
    # Parse the command line arguments.
    parser = ArgumentParser()
    parser.add_argument("-kr", "--key-required", action="store_true")
    parser.add_argument("-kp", "--key-present", action="store_true", default=None)

    # Extract their values.
    key_required = parser.parse_args().key_required
    key_present = parser.parse_args().key_present

    # Train the agent.
    main(key_required=key_required, key_present=key_present)
