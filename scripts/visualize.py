# Import standard library packages.
from argparse import ArgumentParser
from typing import cast

# Import third-party packages.
import numpy as np
import pygame
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

# Import local packages.
from src.agents.neural import make_neural_env


def main(key_required: bool = False, seed: int = 1):
    pygame.init()

    env = DummyVecEnv([lambda: make_neural_env(key_required, render_mode="human")])
    if not key_required:
        env = VecTransposeImage(env)

    model = PPO.load("ppo_room_key" if key_required else "ppo_room")

    env.seed(seed)
    observation = env.reset()
    assert isinstance(observation, np.ndarray)

    for step in range(1000):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                pygame.quit()
                return

        action, _ = model.predict(cast(np.ndarray, observation), deterministic=True)

        print(
            f"Step: {step} | "
            f"Action: {action[0]} | "
            f"Position: {env.get_attr('agent_pos')[0]} | "
            f"Direction: {env.get_attr('agent_dir')[0]}"
        )

        observation, rewards, dones, infos = env.step(action)

        env.render()
        pygame.event.pump()

    env.close()
    pygame.quit()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-kr", "--key-required", action="store_true")
    parser.add_argument("-s", "--seed", type=int, default=1)
    args = parser.parse_args()
    main(key_required=args.key_required, seed=args.seed)
