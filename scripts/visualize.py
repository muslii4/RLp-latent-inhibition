# Import standard library packages.
from argparse import ArgumentParser
from typing import cast

# Import third-party packages.
import pygame
from stable_baselines3 import PPO

# Import local packages.
from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def main(
    model_path: str,
    key_required: bool,
    key_present: bool | None,
    seed: int,
    episodes: int,
) -> None:
    """
    Watch a trained PPO agent play the room environment.

    Args:
        model_path (str):
            Path to a model saved with model.save() (the .zip suffix is optional).

        key_required (bool):
            Whether the door is locked (the key is needed to reach the goal).

        key_present (bool | None):
            Whether a key is placed in the room.
            If None, it follows key_required.

        seed (int):
            Seed for the first episode. Later episodes use seed + episode.

        episodes (int):
            Number of episodes to play.
    """
    room = RoomEnvironment(
        key_required=key_required,
        key_present=key_present,
        door_open=False,
        render_mode="human",
    )
    env = KeyRoomObservation(room)
    model = PPO.load(model_path, device="cpu")

    successes = 0
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            skipped = False
            steps = 0

            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(int(action.item()))
                steps += 1
                env.render()
                for event in pygame.event.get(pygame.KEYDOWN):
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        skipped = True
                        break
                    if event.key == pygame.K_ESCAPE:
                        raise KeyboardInterrupt
                if skipped:
                    break

            successes += terminated
            if skipped:
                outcome = "skipped"
            else:
                outcome = "goal reached" if terminated else "timed out"
            unwrapped = cast(RoomEnvironment, env.unwrapped)
            print(
                f"Episode {episode + 1}: {outcome} after {steps} steps "
                f"| final position: {tuple(unwrapped.agent_pos)}"
            )
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        env.close()

    print(f"Success: {successes}/{episodes}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "-m", "--model", default=None, help="Path to a saved PPO model."
    )
    parser.add_argument("-kr", "--key-required", action="store_true")
    parser.add_argument(
        "-kp",
        "--key-present",
        action="store_true",
        default=None,
        help="Force a key into the room even when it is not required.",
    )
    parser.add_argument("-s", "--seed", type=int, default=1)
    parser.add_argument("-e", "--episodes", type=int, default=5)
    args = parser.parse_args()
    main(
        model_path=args.model or ("ppo_room_key" if args.key_required else "ppo_room"),
        key_required=args.key_required,
        key_present=args.key_present,
        seed=args.seed,
        episodes=args.episodes,
    )
