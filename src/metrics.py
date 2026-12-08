# Import third-party packages.
import numpy as np
import pandas as pd


def trials_to_criterion(predictions, threshold: float = 0.9) -> int | None:
    """
    First trial (1-indexed) at which the prediction reaches the threshold.

    Returns None if it never does (right-censored).
    """
    above = np.flatnonzero(np.asarray(predictions) >= threshold)
    return int(above[0]) + 1 if above.size else None


def area_under_curve(values) -> float:
    """Mean of a learning curve (area under the curve, normalised by length)."""
    return float(np.mean(values))


def mean_ci(values) -> tuple[float, float]:
    """Mean and half-width of a 95% confidence interval (normal approximation)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), 0.0
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def summarise_gridworld(data: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """
    Reduce gridworld learning curves to one row per run.

    Columns: steps_to_criterion (first checkpoint at or above the threshold,
    NaN if never reached), reached, auc (mean success rate over checkpoints).
    """
    keys = ["algorithm", "condition", "exposure_steps", "seed"]
    keys = [key for key in keys if key in data.columns]
    rows = []
    for index, run in data.groupby(keys):
        run = run.sort_values("training_steps")
        hit = run[run["success_rate"] >= threshold]
        rows.append(
            {
                **dict(zip(keys, index if isinstance(index, tuple) else (index,))),
                "steps_to_criterion": (
                    hit["training_steps"].iloc[0] if len(hit) else np.nan
                ),
                "reached": len(hit) > 0,
                "auc": area_under_curve(run["success_rate"]),
            }
        )
    return pd.DataFrame(rows)
