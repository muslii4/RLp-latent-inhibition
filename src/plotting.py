# Import standard library packages.
from pathlib import Path

# Import third-party packages.
import matplotlib.pyplot as plt
import pandas as pd


def plot_curves(data: pd.DataFrame, path: Path) -> None:
    """
    Plot mean success rates and 95% confidence intervals across training steps.

    Creates a grid of subplots with algorithms as rows and exposure lengths
    as columns. Each panel displays the learning curves for the corresponding
    algorithm and exposure condition. The no-exposure baseline is included
    in every panel of its respective algorithm for comparison.

    Args:
        data (pd.DataFrame): DataFrame containing experimental results.
            Expected columns include ``algorithm``, ``exposure_steps``,
            ``condition``, ``training_steps``, and ``success_rate``.
        path (Path): File path where the resulting figure is saved.

    Returns:
        None: Saves the generated figure to the specified path.
    """
    exposures = sorted(e for e in data["exposure_steps"].unique() if e > 0)
    algorithms = sorted(data["algorithm"].unique())
    fig, axes = plt.subplots(
        len(algorithms),
        len(exposures),
        figsize=(5 * len(exposures), 4 * len(algorithms)),
        sharey=True,
        squeeze=False,
    )

    for row, algorithm in zip(axes, algorithms):
        own = data[data["algorithm"] == algorithm]
        baseline = own[own["exposure_steps"] == 0]
        for ax, exposure in zip(row, exposures):
            subset = pd.concat([own[own["exposure_steps"] == exposure], baseline])
            for condition, group in subset.groupby("condition"):
                stats = group.groupby("training_steps")["success_rate"].agg(
                    ["mean", "sem"]
                )
                ci = 1.96 * stats["sem"].fillna(0)
                ax.plot(stats.index, stats["mean"], marker="o", label=condition)
                ax.fill_between(
                    stats.index, stats["mean"] - ci, stats["mean"] + ci, alpha=0.2
                )
            ax.set_title(f"{algorithm}, exposure {exposure:,} steps")
            ax.set_xlabel("Locked room training steps")
        row[0].set_ylabel("Success rate")

    axes[0][-1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_auc(summary: pd.DataFrame, path: Path) -> None:
    """
    Plot area-under-the-curve (AUC) values for each experimental condition.

    Creates one subplot per algorithm. Each experimental condition displays
    individual AUC values as scatter points, with a horizontal black line
    indicating the mean AUC across random seeds.

    The x-axis labels combine the experimental condition and exposure length.

    Args:
        summary (pd.DataFrame): DataFrame containing aggregated experimental
            results. Expected columns include ``algorithm``, ``condition``,
            ``exposure_steps``, and ``auc``.
        path (Path): File path where the resulting figure is saved.

    Returns:
        None: Saves the generated figure to the specified path.
    """
    summary = summary.assign(
        label=summary["condition"] + "\n" + summary["exposure_steps"].map("{:,}".format)
    )
    algorithms = sorted(summary["algorithm"].unique())
    fig, axes = plt.subplots(
        1, len(algorithms), figsize=(5 * len(algorithms), 4), sharey=True, squeeze=False
    )

    for ax, algorithm in zip(axes[0], algorithms):
        own = summary[summary["algorithm"] == algorithm]
        labels = sorted(own["label"].unique())
        for i, label in enumerate(labels):
            values = own[own["label"] == label]["auc"]
            ax.scatter([i] * len(values), values, alpha=0.6)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color="black")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(algorithm)

    axes[0][0].set_ylabel("AUC (mean success rate over checkpoints)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
