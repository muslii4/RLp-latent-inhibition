# Import standard library packages.
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
class QLearningConfig:
    """
    Configuration parameters for tabular Q-learning.
    """

    learning_rate: float
    discount: float
    epsilon: float
    epsilon_min: float
    epsilon_decay: float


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
    groups: list[GroupConfig]
    ppo: PPOConfig | None = None
    qlearning: QLearningConfig | None = None
    algorithm: str = "ppo"


def config_from_mapping(raw: Mapping[str, Any]) -> ExperimentConfig:
    """
    Convert a mapping of experiment settings into an ExperimentConfig.

    Args:
        raw: Mapping containing the loaded experiment settings.

    Returns:
        An ExperimentConfig instance containing the mapped settings.
    """
    algorithm = raw.get("algorithm", "ppo")
    ppo = None if raw.get("ppo") is None else PPOConfig(**raw["ppo"])
    qlearning = (
        None if raw.get("qlearning") is None else QLearningConfig(**raw["qlearning"])
    )

    if algorithm == "ppo" and ppo is None:
        raise ValueError("The PPO configuration block is required for the PPO agent.")
    if algorithm == "qlearning" and qlearning is None:
        raise ValueError(
            "The Q-learning configuration block is required for the Q-learning agent."
        )

    return ExperimentConfig(
        seed_start=raw["seed_start"],
        seeds=raw["seeds"],
        workers=raw["workers"],
        exposure_steps=raw["exposure_steps"],
        training_steps=raw["training_steps"],
        checkpoints=raw["checkpoints"],
        evaluation_episodes=raw["evaluation"]["episodes"],
        groups=[GroupConfig(**g) for g in raw["groups"]],
        ppo=ppo,
        qlearning=qlearning,
        algorithm=algorithm,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """
    Load experiment configuration from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        An ExperimentConfig instance containing the loaded settings.
    """
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise TypeError("The experiment configuration must be a mapping.")
    return config_from_mapping(raw)
