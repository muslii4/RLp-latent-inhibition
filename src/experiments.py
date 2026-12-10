# Import standard library packages.
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any, cast

# Import third-party packages.
import pandas as pd
import torch
from stable_baselines3 import PPO

# Import local packages.
from src.agents.linear import LinearQAgent
from src.agents.qlearning import QLearningAgent
from src.config import ExperimentConfig
from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def make_env(
    *, key_required: bool = False, key_present: bool | None = None
) -> KeyRoomObservation:
    """
    Create a room environment whose door starts closed.

    A key in the unlocked pre-exposure room is a passive cue.

    Args:
        key_required (bool): Whether the key is required to unlock the door.
        key_present (bool | None): Whether a key is placed in the room. If None,
            it follows key_required.

    Returns:
        KeyRoomObservation: The wrapped environment.
    """
    return KeyRoomObservation(
        RoomEnvironment(
            key_required=key_required,
            key_present=key_present,
            door_open=False,
            passive_key=not key_required,
        )
    )


def make_agent(
    algorithm: str,
    env: KeyRoomObservation,
    seed: int,
    config: ExperimentConfig,
) -> PPO | QLearningAgent | LinearQAgent:
    """
    Create the agent selected by the experiment configuration.

    Args:
        algorithm (str): Agent algorithm. Supported values are "ppo",
            "qlearning", and "linear".
        env (KeyRoomObservation): Environment used to initialise the agent.
        seed (int): Random seed used by the agent.
        config (ExperimentConfig): Experiment configuration containing
            the algorithm-specific parameters.

    Returns:
        PPO | QLearningAgent | LinearQAgent: The constructed agent.

    Raises:
        ValueError: If the required algorithm configuration is missing or
            the specified algorithm is not supported.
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


def evaluate(
    agent: PPO | QLearningAgent | LinearQAgent,
    env: KeyRoomObservation,
    episodes: int,
) -> float:
    """
    Evaluate an agent by measuring its goal-reaching success rate.

    Each episode uses its index as the environment reset seed. The agent
    acts deterministically, and an episode counts as successful if it
    terminates by reaching the goal.

    Args:
        agent (PPO | QLearningAgent | LinearQAgent): Agent to evaluate.
        env (KeyRoomObservation): Environment used for evaluation.
        episodes (int): Number of evaluation episodes.

    Returns:
        float: Fraction of episodes in which the agent reaches the goal.
    """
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


def train_qlearning(
    agent: QLearningAgent | LinearQAgent,
    env: KeyRoomObservation,
    steps: int,
) -> int:
    """
    Train a Q-learning agent for at least the requested number of steps.

    Episodes are run until termination or truncation. The total step count
    may exceed the requested number because training completes the current
    episode before stopping. Exploration is decayed after each episode.

    Args:
        agent (QLearningAgent | LinearQAgent): Q-learning agent to train.
        env (KeyRoomObservation): Environment used for training.
        steps (int): Minimum number of environment steps to perform.

    Returns:
        int: Actual number of environment steps performed.
    """
    total = 0
    while total < steps:
        obs, _ = env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            state: Any = agent.state(obs)
            action_index = agent.act(state, explore=True)
            obs, reward, terminated, truncated, _ = env.step(
                int(agent.actions[action_index])
            )
            next_state: Any = agent.state(obs)
            reward = float(reward)
            agent.update(state, action_index, reward, next_state, terminated)
            total += 1
        agent.decay_epsilon()
    return total


def learning_curve(
    key_present: bool | None,
    exposure_steps: int,
    seed: int,
    config: ExperimentConfig,
) -> list[float]:
    """
    Generate a learning curve for an agent in the locked-room task.

    Optionally pre-exposes the agent to an environment with a different
    key configuration before training it in the locked-room environment.
    The agent is evaluated before training and after each training
    checkpoint.

    PPO and Q-learning agents use their respective training procedures.

    Args:
        key_present (bool | None): Whether a key is present during
            pre-exposure. If None, the environment follows its default.
        exposure_steps (int): Number of pre-exposure training steps.
            A value of zero skips pre-exposure.
        seed (int): Random seed used to initialise the experiment.
        config (ExperimentConfig): Experiment configuration containing
            algorithm, training, evaluation, and checkpoint parameters.

    Returns:
        list[float]: Success rates at the initial evaluation and at each
            subsequent training checkpoint.

    Raises:
        ValueError: If the configured algorithm is not supported.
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

        agent = cast(PPO, make_agent("ppo", start_env, seed, config))

        if exposure_steps > 0:
            agent.learn(exposure_steps)
            agent.set_env(training)
            env = agent.get_env()
            if env is not None:
                env.seed(seed + 10_000)

        rates = [evaluate(agent, evaluation, config.evaluation_episodes)]
        for _ in range(config.checkpoints):
            agent.learn(config.training_steps, reset_num_timesteps=False)
            rates.append(evaluate(agent, evaluation, config.evaluation_episodes))
        return rates

    if algorithm in ("qlearning", "linear"):
        agent = cast(
            QLearningAgent | LinearQAgent,
            make_agent(algorithm, training, seed, config),
        )
        agent_config = config.qlearning if algorithm == "qlearning" else config.linear

        if exposure_steps > 0:
            exposure = make_env(key_present=key_present)
            exposure.reset(seed=seed)
            train_qlearning(agent, exposure, exposure_steps)
            # Use an independent but reproducible layout stream for training.
            if agent_config is not None:
                agent.epsilon = agent_config.epsilon

            training.reset(seed=seed + 10_000)
        else:
            training.reset(seed=seed)

        rates = [evaluate(agent, evaluation, config.evaluation_episodes)]
        for _ in range(config.checkpoints):
            train_qlearning(agent, training, config.training_steps)
            rates.append(evaluate(agent, evaluation, config.evaluation_episodes))
        return rates

    raise ValueError(f"Unknown algorithm: {algorithm}")


def _run_one(
    job: tuple[str, bool | None, int, int, ExperimentConfig],
) -> list[dict[str, Any]]:
    """
    Execute one experiment job in a worker process.

    Sets the PyTorch thread count to one, runs the learning experiment,
    and formats the resulting learning curve as a list of records.
    This function is defined at module level so it can be pickled by
    ProcessPoolExecutor.

    Args:
        job (tuple[str, bool | None, int, int, ExperimentConfig]): Experiment
            job containing the condition name, key-presence setting,
            exposure length, random seed, and experiment configuration.

    Returns:
        list[dict[str, Any]]: One record per evaluation checkpoint, containing
            the algorithm, condition, exposure length, seed, training steps,
            and success rate.
    """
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


def build_jobs(
    config: ExperimentConfig,
) -> list[tuple[str, bool | None, int, int, ExperimentConfig]]:
    """
    Construct all experiment jobs from the experiment configuration.

    Generates one job for every combination of exposure condition and
    random seed. A zero-exposure condition is represented separately as
    "no_exposure"; non-zero exposure lengths generate jobs for each
    configured experimental group.

    Args:
        config (ExperimentConfig): Experiment configuration containing
            seeds, exposure lengths, and experimental groups.

    Returns:
        list[tuple[str, bool | None, int, int, ExperimentConfig]]: Experiment
            jobs containing the condition name, key-presence setting,
            exposure length, random seed, and configuration.
    """
    seeds = range(config.seed_start, config.seed_start + config.seeds)
    conditions = []
    for exposure in config.exposure_steps:
        if exposure == 0:
            conditions.append(("no_exposure", None, 0))
        else:
            conditions += [(g.name, g.key_present, exposure) for g in config.groups]
    return [(*c, seed, config) for c, seed in product(conditions, seeds)]


def run_all(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run all configured experiments in parallel.

    Builds the experiment jobs, distributes them across a process pool,
    collects the learning-curve records, and reports progress as jobs
    complete.

    Args:
        config (ExperimentConfig): Experiment configuration containing
            the worker count and all experiment parameters.

    Returns:
        pd.DataFrame: Combined learning-curve data for all experiment runs.
    """
    jobs = build_jobs(config)
    print(f"{len(jobs)} runs on {config.workers} workers")
    rows = []
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        for i, result in enumerate(pool.map(_run_one, jobs), start=1):
            rows += result
            print(f"{i}/{len(jobs)} done")
    return pd.DataFrame(rows)
