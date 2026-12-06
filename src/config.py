# Import standard library packages.
from dataclasses import dataclass
from pathlib import Path

# Import third-party packages.
import yaml


@dataclass(frozen=True)
class PPOConfig:
    """
    Configuration parameters for PPO training.
    """

    learning_rate: float
    ent_coef: float
    n_steps: int
    batch_size: int
    device: str = "cpu"


@dataclass(frozen=True)
class GroupConfig:
    """
    Configuration for an experimental group.
    """

    name: str
    key_present: bool


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Configuration parameters for an experiment.
    """

    seed_start: int
    seeds: int
    workers: int
    exposure_steps: list[int]
    training_steps: int
    checkpoints: int
    evaluation_episodes: int
    ppo: PPOConfig
    groups: list[GroupConfig]


def load_config(path: str | Path) -> ExperimentConfig:
    """
    Load experiment configuration from a YAML file.

    Args:
        path (str): Path to the YAML configuration file.

    Returns:
        An ExperimentConfig instance containing the loaded settings.
    """
    raw = yaml.safe_load(Path(path).read_text())
    return ExperimentConfig(
        seed_start=raw["seed_start"],
        seeds=raw["seeds"],
        workers=raw["workers"],
        exposure_steps=raw["exposure_steps"],
        training_steps=raw["training_steps"],
        checkpoints=raw["checkpoints"],
        evaluation_episodes=raw["evaluation"]["episodes"],
        ppo=PPOConfig(**raw["ppo"]),
        groups=[GroupConfig(**g) for g in raw["groups"]],
    )
