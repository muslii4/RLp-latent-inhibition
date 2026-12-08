# Import standard library packages.
from argparse import ArgumentParser
from pathlib import Path
from typing import cast

# Import local packages.
from src.agents.linear import LinearQAgent
from src.environment import RoomEnvironment
from src.experiments import evaluate, make_env, train_qlearning


def main(
    key_required: bool,
    key_present: bool | None,
    steps: int,
    report_every: int,
    episodes: int,
    seed: int,
    learning_rate: float,
    epsilon_decay: float,
    save: Path | None,
) -> None:
    """
    Train a LinearQAgent in the room and report its success rates.

    The agent is trained in a configurable room and evaluated in both the
    training room and a locked room. Success rates are periodically reported
    to compare the agent's performance across the two environments.

    Once training is complete, the agent's weights can optionally be saved
    to the specified path.

    Args:
        key_required (bool): Whether the training room requires a key to unlock.
        key_present (bool | None): Whether a key is present in the training room.
            If ``None``, the environment uses its default key configuration.
        steps (int): Total number of training steps.
        report_every (int): Number of training steps between progress reports.
        episodes (int): Number of evaluation episodes per environment.
        seed (int): Random seed used to initialize the agent and training environment.
        learning_rate (float): Learning rate used by the Q-learning agent.
        epsilon_decay (float): Multiplicative decay factor applied to the
            exploration rate.
        save (Path | None): Path where the trained agent's weights are saved.
            If ``None``, the agent's weights are not saved.
    """
    train_env = make_env(key_required=key_required, key_present=key_present)
    eval_train = make_env(key_required=key_required, key_present=key_present)
    eval_locked = make_env(key_required=True)

    room = cast(RoomEnvironment, train_env.unwrapped)
    agent = LinearQAgent(
        learning_rate=learning_rate,
        epsilon_decay=epsilon_decay,
        width=room.width,
        height=room.height,
        seed=seed,
    )
    train_env.reset(seed=seed)

    trained = 0
    while trained < steps:
        trained += train_qlearning(agent, train_env, report_every)
        own = evaluate(agent, eval_train, episodes)
        locked = evaluate(agent, eval_locked, episodes)
        print(
            f"steps={trained:>8,} eps={agent.epsilon:.2f} "
            f"success(train room)={own:.0%} success(locked room)={locked:.0%}"
        )

    if save is not None:
        agent.save(save)
        print(f"Saved weights to {save}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-kr", "--key-required", action="store_true")
    parser.add_argument("-kp", "--key-present", action="store_true", default=None)
    parser.add_argument("-n", "--steps", type=int, default=100_000)
    parser.add_argument("-r", "--report-every", type=int, default=10_000)
    parser.add_argument("-e", "--episodes", type=int, default=30)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("-lr", "--learning-rate", type=float, default=0.05)
    parser.add_argument("-d", "--epsilon-decay", type=float, default=0.99)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()
    main(
        key_required=args.key_required,
        key_present=args.key_present,
        steps=args.steps,
        report_every=args.report_every,
        episodes=args.episodes,
        seed=args.seed,
        learning_rate=args.learning_rate,
        epsilon_decay=args.epsilon_decay,
        save=args.save,
    )
