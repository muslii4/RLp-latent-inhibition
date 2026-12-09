# Import standard library packages.
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Import third-party packages.
import hydra
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from omegaconf import DictConfig, OmegaConf

# Import local packages.
from src.config import config_from_mapping
from src.experiments import run_all


def plot(data: pd.DataFrame, path: Path) -> None:
    """
    Plot success rates across exposure lengths.

    Creates one subplot per exposure length, comparing experimental
    conditions using mean success rates and 95% confidence intervals.

    Args:
        data (pd.DataFrame): DataFrame containing experiment results.
        path (Path): Path where the resulting figure is saved.
    """
    exposures = sorted(e for e in data["exposure_steps"].unique() if e > 0)
    baseline = data[data["exposure_steps"] == 0]
    fig, axes = plt.subplots(
        1, len(exposures), figsize=(5 * len(exposures), 4), sharey=True, squeeze=False
    )

    for ax, exposure in zip(axes[0], exposures):
        subset = pd.concat([data[data["exposure_steps"] == exposure], baseline])
        for condition, group in subset.groupby("condition"):
            stats = group.groupby("training_steps")["success_rate"].agg(["mean", "sem"])
            ci = 1.96 * stats["sem"].fillna(0)
            ax.plot(stats.index, stats["mean"], marker="o", label=condition)
            ax.fill_between(
                stats.index, stats["mean"] - ci, stats["mean"] + ci, alpha=0.2
            )
        ax.set_title(f"Exposure: {exposure:,} steps")
        ax.set_xlabel("Locked room training steps")

    axes[0][0].set_ylabel("Success rate")
    axes[0][-1].legend()
    if "algorithm" in data.columns:
        fig.suptitle(f"Algorithm: {data['algorithm'].iloc[0]}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def run(cfg: DictConfig) -> None:
    """
    Run experiments and save their results.

    Converts the Hydra configuration, executes all experiments, and saves
    the resulting data and visualization.

    Args:
        cfg: Experiment settings provided by Hydra.
    """
    raw = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("The Hydra configuration must be a mapping.")
    config = config_from_mapping(raw)

    if config.algorithm == "qlearning" and config.qlearning is None:
        raise ValueError("The Q-learning configuration block is missing.")
    if config.algorithm == "ppo" and config.ppo is None:
        raise ValueError("The PPO configuration block is missing.")

    run_dir = Path("results/data") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    (run_dir / "run.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))

    data = run_all(config)
    data.to_csv(run_dir / "curves.csv", index=False)

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    plot(
        data,
        Path("results/figures") / f"{run_dir.name}-{config.algorithm}.png",
    )
    print(f"Saved to {run_dir}")


@hydra.main(version_base="1.2", config_path="../configs", config_name="experiment")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
