# Import standard library packages.
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import cast

# Import third-party packages.
import pandas as pd
import torch
from stable_baselines3 import PPO

# Import local packages.
from src.agents.qlearning import QLearningAgent
from src.agents.linear import LinearQAgent
from src.config import ExperimentConfig
from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def make_env(
    *, key_required: bool = False, key_present: bool | None = None
) -> KeyRoomObservation:
    """
    Create a room environment whose door starts closed.

    Args:
        key_required (bool):
            Whether the key is required to unlock the door.

        key_present (bool | None):
            Whether a key is placed in the room. If None, it follows
            key_required.

    Returns:
        KeyRoomObservation: The wrapped environment.
    """
    return KeyRoomObservation(
        RoomEnvironment(
            key_required=key_required,
            key_present=key_present,
            door_open=False,
        )
    )


def make_agent(
    algorithm: str,
    env: KeyRoomObservation,
    seed: int,
    config: ExperimentConfig,
):
    """
    Create the agent selected by the experiment configuration.

    Args:
        algorithm (str): Either "ppo" or "qlearning".

        env (KeyRoomObservation): Environment used to size the agent.

        seed (int): Random seed for the agent.

        config (ExperimentConfig): Experiment configuration.

    Returns:
        The PPO or Q-learning agent.
    """
    if algorithm == "ppo":
        ppo = config.ppo
        if ppo is None:
            raise ValueError("The PPO configuration block is missing.")
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=ppo.learning_rate,
            ent_coef=ppo.ent_coef,
            n_steps=ppo.n_steps,
            batch_size=ppo.batch_size,
            seed=seed,
            device=ppo.device,
        )

    if algorithm == "qlearning":
        qlearning = config.qlearning
        if qlearning is None:
            raise ValueError("The Q-learning configuration block is missing.")
        room = cast(RoomEnvironment, env.unwrapped)
        return QLearningAgent(
            learning_rate=qlearning.learning_rate,
            discount=qlearning.discount,
            epsilon=qlearning.epsilon,
            epsilon_min=qlearning.epsilon_min,
            epsilon_decay=qlearning.epsilon_decay,
            width=room.width,
            height=room.height,
            seed=seed,
        )

    if algorithm == "linear":
        linear = config.linear
        if linear is None:
            raise ValueError("The linear configuration block is missing.")
        room = cast(RoomEnvironment, env.unwrapped)
        return LinearQAgent(
            learning_rate=linear.learning_rate,
            discount=linear.discount,
            epsilon=linear.epsilon,
            epsilon_min=linear.epsilon_min,
            epsilon_decay=linear.epsilon_decay,
            width=room.width,
            height=room.height,
            seed=seed,
        )

    raise ValueError(f"Unknown algorithm: {algorithm}")


def evaluate(agent, env, episodes: int) -> float:
    """Return the fraction of episodes in which the goal is reached."""
    goals = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        terminated = truncated = False
        while not (terminated or truncated):
            prediction = agent.predict(obs, deterministic=True)
            action = prediction[0] if isinstance(prediction, tuple) else prediction
            obs, _, terminated, truncated, _ = env.step(int(action))
        goals += terminated
    return goals / episodes


def train_qlearning(agent: QLearningAgent | LinearQAgent, env, steps: int) -> int:
    """
    Train a Q-learning agent for at least the requested number of steps.

    Episodes are always completed before the loop stops, so the returned
    step count can exceed the budget by at most one episode.

    Args:
        agent (QLearningAgent): Agent to train.

        env: Environment to train on.

        steps (int): Minimum number of environment steps.

    Returns:
        int: Number of environment steps actually taken.
    """
    total = 0
    while total < steps:
        obs, _ = env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            state = agent.state(obs)
            action_index = agent.act(state, explore=True)
            obs, reward, terminated, truncated, _ = env.step(
                int(agent.actions[action_index])
            )
            agent.update(state, action_index, reward, agent.state(obs), terminated)
            total += 1
        agent.decay_epsilon()
    return total


def learning_curve(
    key_present: bool | None,
    exposure_steps: int,
    seed: int,
    config: ExperimentConfig,
) -> list[float]:
    """Pre-expose (optionally), then train on the locked room.

    Returns success rates at 0, 1, ..., config.checkpoints checkpoints.
    """
    training = make_env(key_required=True)
    evaluation = make_env(key_required=True)
    algorithm = config.algorithm

    if algorithm == "ppo":
        # With zero exposure the model starts directly on the locked room.
        if exposure_steps > 0:
            start_env = make_env(key_present=key_present)
        else:
            start_env = training

        agent = make_agent("ppo", start_env, seed, config)

        if exposure_steps > 0:
            agent.learn(exposure_steps)
            agent.set_env(training)

        rates = [evaluate(agent, evaluation, config.evaluation_episodes)]
        for _ in range(config.checkpoints):
            agent.learn(config.training_steps, reset_num_timesteps=False)
            rates.append(evaluate(agent, evaluation, config.evaluation_episodes))
        return rates

    if algorithm in ("qlearning", "linear"):
        agent = make_agent(algorithm, training, seed, config)

        if exposure_steps > 0:
            exposure = make_env(key_present=key_present)
            exposure.reset(seed=seed)
            train_qlearning(agent, exposure, exposure_steps)
            # Use an independent but reproducible layout stream for training.
            training.reset(seed=seed + 10_000)
        else:
            training.reset(seed=seed)

        rates = [evaluate(agent, evaluation, config.evaluation_episodes)]
        for _ in range(config.checkpoints):
            train_qlearning(agent, training, config.training_steps)
            rates.append(evaluate(agent, evaluation, config.evaluation_episodes))
        return rates

    raise ValueError(f"Unknown algorithm: {algorithm}")


def _run_one(job) -> list[dict]:
    """Worker: one (condition, seed) run. Must be top-level to be picklable."""
    torch.set_num_threads(1)
    condition, key_present, exposure_steps, seed, config = job
    rates = learning_curve(key_present, exposure_steps, seed, config)
    return [
        {
            "algorithm": config.algorithm,
            "condition": condition,
            "exposure_steps": exposure_steps,
            "seed": seed,
            "training_steps": i * config.training_steps,
            "success_rate": rate,
        }
        for i, rate in enumerate(rates)
    ]


def build_jobs(config: ExperimentConfig) -> list[tuple]:
    seeds = range(config.seed_start, config.seed_start + config.seeds)
    conditions = []
    for exposure in config.exposure_steps:
        if exposure == 0:
            conditions.append(("no_exposure", None, 0))
        else:
            conditions += [(g.name, g.key_present, exposure) for g in config.groups]
    return [(*c, seed, config) for c, seed in product(conditions, seeds)]


def run_all(config: ExperimentConfig) -> pd.DataFrame:
    jobs = build_jobs(config)
    print(f"{len(jobs)} runs on {config.workers} workers")
    rows = []
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        for i, result in enumerate(pool.map(_run_one, jobs), start=1):
            rows += result
            print(f"{i}/{len(jobs)} done")
    return pd.DataFrame(rows)
