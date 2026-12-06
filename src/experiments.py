# Import standard library packages.
from concurrent.futures import ProcessPoolExecutor
from itertools import product

# Import third-party packages.
import pandas as pd
import torch
from stable_baselines3 import PPO

# Import local packages.
from src.config import ExperimentConfig
from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def evaluate(model, env, episodes: int) -> float:
    """Return the fraction of episodes in which the goal is reached."""
    goals = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        done = terminated = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action.item()))
            done = terminated or truncated
        goals += terminated
    return goals / episodes


def learning_curve(
    key_present: bool | None,
    exposure_steps: int,
    seed: int,
    config: ExperimentConfig,
) -> list[float]:
    """Pre-expose (optionally), then train on the locked room.

    Returns success rates at 0, 1, ..., config.checkpoints checkpoints.
    """
    training = KeyRoomObservation(RoomEnvironment(key_required=True))
    evaluation = KeyRoomObservation(RoomEnvironment(key_required=True))

    # With zero exposure the model starts directly on the locked room.
    if exposure_steps > 0:
        start_env = KeyRoomObservation(RoomEnvironment(key_present=key_present))
    else:
        start_env = training

    model = PPO(
        "MlpPolicy",
        start_env,
        learning_rate=config.ppo.learning_rate,
        ent_coef=config.ppo.ent_coef,
        n_steps=config.ppo.n_steps,
        batch_size=config.ppo.batch_size,
        seed=seed,
        device=config.ppo.device,
    )

    if exposure_steps > 0:
        model.learn(exposure_steps)
        model.set_env(training)

    rates = [evaluate(model, evaluation, config.evaluation_episodes)]
    for _ in range(config.checkpoints):
        model.learn(config.training_steps, reset_num_timesteps=False)
        rates.append(evaluate(model, evaluation, config.evaluation_episodes))
    return rates


def _run_one(job) -> list[dict]:
    """Worker: one (condition, seed) run. Must be top-level to be picklable."""
    torch.set_num_threads(1)
    condition, key_present, exposure_steps, seed, config = job
    rates = learning_curve(key_present, exposure_steps, seed, config)
    return [
        {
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
