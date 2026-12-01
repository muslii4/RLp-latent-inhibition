from argparse import ArgumentParser

# Import third party packages.
import pygame

# Import local packages.
from src.agents.neural import NeuralAgent

# Initialize pygame to avoid error on program exit.
pygame.init()


def main(key_required: bool = False):
    # Create and train the agent.
    agent = NeuralAgent(learning_rate=0.001, key_required=key_required)
    agent.update(total_timesteps=65536 if key_required else 500000)
    agent._model.save("ppo_room_key" if key_required else "ppo_room")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--key-required", action="store_true")
    main(key_required=parser.parse_args().key_required)
