# Import standard library packages.
from argparse import ArgumentParser
from pathlib import Path

# Import third-party packages.
import pandas as pd

# Import local packages.
from src.metrics import summarise_gridworld
from src.plotting import plot_auc, plot_curves


def main(runs: list[Path], output: Path, threshold: float) -> None:
    """
    Plot learning curves and per-seed summaries from saved experiment runs.

    Each run folder is expected to contain a curves.csv file. The results are
    combined, summarised by algorithm, condition, and exposure length, and
    displayed as a table. Learning curves and AUC figures are then saved.

    Args:
        runs (list[Path]): Run folders in results/data, each containing a
            curves.csv file.
        output (Path): Output prefix for the figures. The suffixes
            -curves.png and -auc.png are appended to the filename.
        threshold (float): Success rate required for an experiment to count
            as having learned the task.

    Returns:
        None: Prints the summary table and saves the learning curve and AUC
            figures to the output directory.
    """
    frames = []
    for run in runs:
        frame = pd.read_csv(run / "curves.csv")
        if "algorithm" not in frame.columns:  # runs from before Q-learning were PPO
            frame["algorithm"] = "ppo"
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    summary = summarise_gridworld(data, threshold)
    table = summary.groupby(["algorithm", "condition", "exposure_steps"]).agg(
        reached=("reached", "mean"),
        median_steps=("steps_to_criterion", "median"),
        auc=("auc", "mean"),
    )
    print(table.round(3).to_string())

    output.parent.mkdir(parents=True, exist_ok=True)
    plot_curves(data, output.with_name(output.name + "-curves.png"))
    plot_auc(summary, output.with_name(output.name + "-auc.png"))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("results/figures/summary")
    )
    parser.add_argument("-t", "--threshold", type=float, default=0.8)
    args = parser.parse_args()
    main(args.runs, args.output, args.threshold)
