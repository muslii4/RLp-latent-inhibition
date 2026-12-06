# Import standard library packages.
import shutil
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

# Import third-party packages.
import matplotlib.pyplot as plt
import pandas as pd

# Import local packages.
from src.config import load_config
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
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(config_path: Path) -> None:
    """
    Run experiments and save their results.

    Loads the experiment configuration, creates a timestamped results
    directory, executes all experiments, and saves the resulting data
    and visualization.

    Args:
        config_path (Path): Path to the experiment YAML configuration file.
    """
    config = load_config(config_path)

    run_dir = Path("results/data") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    shutil.copy(config_path, run_dir / "config.yaml")

    data = run_all(config)
    data.to_csv(run_dir / "curves.csv", index=False)

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    plot(data, Path("results/figures") / f"{run_dir.name}.png")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("configs/experiment.yaml")
    )
    main(parser.parse_args().config)
