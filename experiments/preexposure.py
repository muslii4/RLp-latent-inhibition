# Import standard library packages.
import shutil
from argparse import ArgumentParser
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

# Import third-party packages.
import matplotlib.pyplot as plt
import pandas as pd
import yaml

# Import local packages.
from src.config import load_config
from src.experiments import run_all
from src.plotting import plot_curves


def main(config_path: Path, algorithm: str | None = None) -> None:
    """
    Run experiments and save their results.

    Loads the experiment configuration, creates a timestamped results
    directory, executes all experiments, and saves the resulting data
    and visualization.

    Args:
        config_path (Path): Path to the experiment YAML configuration file.

        algorithm (str | None):
            Optional agent override ("ppo" or "qlearning"). If None, the
            value from the configuration file is used.
    """
    config = load_config(config_path)
    if algorithm is not None:
        config = replace(config, algorithm=algorithm)

    if config.algorithm == "qlearning" and config.qlearning is None:
        raise ValueError("The Q-learning configuration block is missing.")
    if config.algorithm == "ppo" and config.ppo is None:
        raise ValueError("The PPO configuration block is missing.")
    if config.algorithm == "linear" and config.linear is None:
        raise ValueError("The Linear configuration block is missing.")

    run_dir = Path("results/data") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    shutil.copy(config_path, run_dir / "config.yaml")
    (run_dir / "run.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))

    data = run_all(config)
    data.to_csv(run_dir / "curves.csv", index=False)

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    plot_curves(
        data,
        Path("results/figures") / f"{run_dir.name}-{config.algorithm}.png",
    )
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("configs/experiment.yaml")
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        choices=["ppo", "qlearning", "linear"],
        default=None,
        help="Override the algorithm from the configuration file.",
    )
    args = parser.parse_args()
    main(args.config, args.algorithm)
