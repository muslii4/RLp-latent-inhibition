# Import third party packages.
import pygame

# Import local packages.
from src.agents.neural import NeuralAgent

# Initialize pygame to avoid error on program exit.
pygame.init()


def main():
    # Create and train the agent.
    agent = NeuralAgent(learning_rate=0.0003)
    agent.update(total_timesteps=100000)
    agent._model.save("ppo_room")


if __name__ == "__main__":
    main()
