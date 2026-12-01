from typing import cast

import numpy as np
import pygame
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from src.environment import RoomEnvironment


def main():
    pygame.init()

    env = DummyVecEnv(
        [lambda: ImgObsWrapper(FullyObsWrapper(RoomEnvironment(render_mode="human")))]
    )

    env = VecTransposeImage(env)

    model = PPO.load("ppo_room")

    observation = env.reset()
    assert isinstance(observation, np.ndarray)

    for step in range(1000):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                pygame.quit()
                return

        action, _ = model.predict(cast(np.ndarray, observation), deterministic=False)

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
    main()
